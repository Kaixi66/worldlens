"""WorldLens (V7.12) regression tests: sampling, data pipeline, objective, diagnostics, training utilities."""
import copy
import csv
import math
import random
from pathlib import Path
from types import SimpleNamespace

import cv2
import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataloader.dataset import RobotWinTaskDataset, WorldLensBatchScaleBatchSampler, collate_fn
from models.model_runner import VLAWrapper
from models.vla_model_fm import (
    VLAModel, calc_flow_matching_loss, graded_soft_logsignature, raw_logsignature_levels,
    sample_cross_episode_indices, worldlens_signature_score)
from train import (
    LossLogger, build_optimizer_and_scheduler, build_worldlens_gradient_parameter_groups,
    compute_shared_gradient_diagnostics, compute_worldlens_weight, parameter_update_diagnostics,
    should_run_worldlens_grad_diagnostics, snapshot_parameters)
from utils.worldlens_health import WorldLensHealthMonitor


# ----------------------------------------------------------------------------- fixtures

@pytest.fixture
def episode_root(tmp_path):
    folder = tmp_path / 'adjust_bottle' / 'demo_clean' / 'data'
    folder.mkdir(parents=True)
    rng = np.random.default_rng(42)
    with h5py.File(folder / 'episode0.hdf5', 'w') as f:
        f['joint_action/vector'] = rng.normal(size=(128, 14)).astype('float32')
        for side in ('left', 'right'):
            f[f'endpose/{side}_endpose'] = rng.normal(size=(128, 6)).astype('float32')
            f[f'endpose/{side}_gripper'] = rng.normal(size=128).astype('float32')
        images = f.create_dataset('observation/head_camera/rgb', (128,), dtype=h5py.vlen_dtype(np.dtype('uint8')))
        for i in range(128):
            images[i] = cv2.imencode('.png', rng.integers(0, 256, (16, 16, 3), dtype=np.uint8))[1]
    return str(tmp_path)


def make_dataset(root, same=4):
    return RobotWinTaskDataset(root,
        indices_config=dict(state_indices=[0], action_indices=list(range(32)), camera_indices=[0]),
        camera_names=['head_camera'], image_size=(16, 16),
        use_worldlens=True, worldlens_sample_ratio=1., worldlens_num_same_episode_negatives=same)


def small_model(depth=1, action_len=17):
    return VLAModel(
        action_dim=14, proprio_dim=2, hidden_dim=32, num_heads=4, depth=depth,
        action_len=action_len, proprio_len=1, num_registers=0,
        dino_feat_dims=(16,), vlm_num_queries=2, adapter_depth=1,
        use_future_feat=False, use_worldlens=True, worldlens_dino_feat_dim=16,
        worldlens_residual_dim=128, worldlens_query_dim=16,
        worldlens_qformer_hidden_dim=32, worldlens_qformer_num_queries=8,
        worldlens_qformer_num_layers=2, worldlens_qformer_num_heads=4)


def loss_inputs(scales, same_counts, tasks=None, seed=0):
    generator = torch.Generator().manual_seed(seed)
    count = len(scales)
    tasks = tasks or ['task'] * count
    return dict(
        action_hidden=torch.randn(count, 17, 32, generator=generator, requires_grad=True),
        world_feature_paths=[torch.randn(s + 1, 5, 16, generator=generator) for s in scales],
        same_episode_negative_features=[
            [torch.randn(s + 1, 5, 16, generator=generator) for _ in range(n)]
            for s, n in zip(scales, same_counts)],
        batch_indices=torch.arange(count),
        interval_starts=torch.zeros(count, dtype=torch.long),
        interval_scales=torch.tensor(scales),
        episode_uids=[f'/{task}/episode{i}' for i, task in enumerate(tasks)],
        absolute_starts=[0] * count,
        task_names=tasks)


def capture(model, monkeypatch):
    """Record the logits / cross indices that the objective hands to its diagnostics."""
    captured = {}
    original = model._worldlens_diagnostics

    def spy(logits, *args):
        captured['logits'] = logits.detach().clone()
        captured['cross_indices'] = args[6]
        return original(logits, *args)
    monkeypatch.setattr(model, '_worldlens_diagnostics', spy)
    return captured


def reference_loss(model, kw, cross_indices, temperature=0.07):
    """Straightforward V7.12 objective: every path encoded on its own."""
    def path_signature(increments, scale):
        time = torch.full((scale, 1), 1.0 / scale)
        return graded_soft_logsignature(*raw_logsignature_levels(torch.cat((increments, time), -1)), scale)[0]

    def world_signature(frames, scale):
        states = model.worldlens_world_encoder(frames)
        return path_signature(states[1:] - states[:-1], scale)

    rows = []
    scales = kw['interval_scales'].tolist()
    for i, scale in enumerate(scales):
        hidden = kw['action_hidden'][i, 1:scale + 1]
        action = path_signature(model.worldlens_action_projector(hidden), scale)
        candidates = [kw['world_feature_paths'][i]] + kw['same_episode_negative_features'][i] + [
            kw['world_feature_paths'][j] for j in cross_indices[i]]
        rows.append(torch.stack([worldlens_signature_score(action, world_signature(c, scale)) for c in candidates]))
    valid = [row for row in rows if len(row) > 1]
    return torch.stack([F.cross_entropy(row[None] / temperature, torch.zeros(1, dtype=torch.long))
                        for row in valid]).mean()


# ----------------------------------------------------------------------------- sampling

class _ScaleEchoDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 160

    def __getitem__(self, item):
        index, scale = item
        return torch.tensor([index, scale], dtype=torch.long)


def test_batch_uniform_scale_sampler_multiworker_and_resume():
    sampler = WorldLensBatchScaleBatchSampler(160, batch_size=8, scales=(1, 2, 4, 8, 16), seed=17)
    loader = torch.utils.data.DataLoader(_ScaleEchoDataset(), batch_sampler=sampler, num_workers=4, prefetch_factor=2)
    seen = []
    for batch in loader:
        assert batch[:, 1].unique().numel() == 1
        seen.append(int(batch[0, 1]))
    assert len(seen) == 20
    for start in range(0, 20, 5):
        assert sorted(seen[start:start + 5]) == [1, 2, 4, 8, 16]

    left = WorldLensBatchScaleBatchSampler(40, 4, (1, 2, 4, 8, 16), seed=9)
    iterator = iter(left)
    for _ in range(3):
        next(iterator)
    state = left.state_dict()
    expected = [next(iterator) for _ in range(4)]
    right = WorldLensBatchScaleBatchSampler(40, 4, (1, 2, 4, 8, 16), seed=999)
    right.load_state_dict(state)
    actual_iterator = iter(right)
    assert [next(actual_iterator) for _ in range(4)] == expected


def _probability_dataset(ratio, scales, episodes):
    dataset = RobotWinTaskDataset.__new__(RobotWinTaskDataset)
    dataset.use_worldlens = True
    dataset.worldlens_sample_ratio = ratio
    dataset.worldlens_scales = scales
    dataset.episode_metadata = [{'task_name': task, 'length': length} for task, length in episodes]
    dataset._build_worldlens_sampling_probabilities()
    return dataset


def test_task_episode_balancing_equalizes_expected_anchors_per_scale():
    dataset = _probability_dataset(0.25, (1, 2, 4, 8, 16), [
        ('task_a', 101), ('task_a', 201), ('task_b', 51), ('task_b', 251)])
    eligible = np.asarray([100.0, 200.0, 50.0, 250.0])
    expected = eligible * dataset._worldlens_episode_probabilities_by_scale[1]
    # 25% of 600 eligible anchors = 150 paths: 75 per task, 37.5 per episode.
    assert np.allclose(expected, [37.5, 37.5, 37.5, 37.5])
    for scale in (2, 4, 8, 16):
        eligible = np.asarray([101.0, 201.0, 51.0, 251.0]) - scale
        expected = eligible * dataset._worldlens_episode_probabilities_by_scale[scale]
        assert np.allclose(expected, expected[0])
        assert math.isclose(expected.sum(), 0.25 * eligible.sum())


def test_task_episode_balancing_waterfills_short_episodes():
    dataset = _probability_dataset(0.5, (1,), [
        ('short_long', 11), ('short_long', 291), ('other', 151), ('other', 151)])
    probabilities = dataset._worldlens_episode_probabilities_by_scale[1]
    assert np.allclose(np.asarray([10.0, 290.0, 150.0, 150.0]) * probabilities, [10.0, 140.0, 75.0, 75.0])
    assert np.all(probabilities <= 1.0)


def test_interval_stays_inside_episode_and_action_chunk():
    dataset = _probability_dataset(1.0, (1, 2, 4, 8, 16), [('task', 100)])
    dataset.chunk_size = 32
    random.seed(7)
    for scale in (1, 2, 4):
        for _ in range(50):
            start, sampled = dataset._sample_worldlens_interval(93, 100, 0, scale)
            assert sampled == scale and 0 <= start and start + scale <= 6
    assert dataset._sample_worldlens_interval(93, 100, 0, 8) is None
    assert dataset._sample_worldlens_interval(99, 100, 0, 1) is None


@pytest.mark.parametrize('scale', [1, 2, 4, 8, 16])
@pytest.mark.parametrize('position', [0, 24, 47])
def test_same_episode_sampling_boundaries_and_shortages(episode_root, scale, position):
    dataset = make_dataset(episode_root)
    position = min(position, 64 - scale - 1)
    legal = {n for n in range(64 - scale) if abs(n - position) >= 2 * scale}
    for _ in range(4):
        starts = dataset._sample_same_episode_starts(position, scale, 64)
        assert len(starts) == len(set(starts)) == min(4, len(legal))
        assert set(starts) <= legal
    if scale == 16 and position == 24:
        assert starts == []


# ----------------------------------------------------------------------------- data pipeline

@pytest.mark.parametrize('scale', [1, 2, 4, 8, 16])
def test_hdf5_paths_use_absolute_positive_start_and_collate_ragged(episode_root, scale, monkeypatch):
    dataset = make_dataset(episode_root)
    monkeypatch.setattr(dataset, '_sample_worldlens_interval', lambda *a, **kw: (7, scale))
    sample = dataset[(0, scale)]
    assert sample['evolution_pixel_values'].shape == (scale + 1, 3, 16, 16)
    assert sample['evolution_absolute_start'] == sample['evolution_observation_start'] + 7
    assert sample['evolution_episode_uid'].endswith('/adjust_bottle/demo_clean/data/episode0.hdf5')
    assert len(sample['same_episode_negative_pixel_values']) == 4
    for start, path in zip(sample['same_episode_negative_starts'], sample['same_episode_negative_pixel_values']):
        assert abs(start - sample['evolution_absolute_start']) >= 2 * scale
        assert path.shape == (scale + 1, 3, 16, 16)
    # A no-candidate positive still survives collate beside a full candidate row.
    empty = copy.deepcopy(sample)
    empty['same_episode_negative_starts'] = []
    empty['same_episode_negative_pixel_values'] = []
    no_anchor = {key: value for key, value in sample.items()
                 if not key.startswith(('evolution_', 'same_episode_'))}
    batch = collate_fn([no_anchor, empty, sample])
    assert batch['evolution_batch_indices'].tolist() == [1, 2]
    assert batch['evolution_starts'].tolist() == [7, 7]
    assert batch['evolution_scales'].tolist() == [scale, scale]
    assert list(map(len, batch['same_episode_negative_pixel_values'])) == [0, 4]
    assert batch['task_name'] == ['adjust_bottle'] * 3


def test_dataset_rejects_requests_without_scale(episode_root):
    with pytest.raises(ValueError, match='index, scale'):
        make_dataset(episode_root)[0]


def test_loading_error_is_not_recursively_resampled(episode_root, monkeypatch):
    dataset = make_dataset(episode_root)
    calls = []

    def broken(*args):
        calls.append(1)
        raise KeyError('missing_required_data')
    monkeypatch.setattr(dataset, '_load_hdf5_data', broken)
    with pytest.raises(RuntimeError, match='missing_required_data') as error:
        dataset[(0, 4)]
    assert len(calls) == 1
    assert isinstance(error.value.__cause__, KeyError)


def test_requested_frames_cannot_silently_disappear(episode_root, monkeypatch):
    dataset = make_dataset(episode_root)
    original = dataset._load_hdf5_data

    def missing(*args):
        result = original(*args)
        del result['evolution_frames']
        return result
    monkeypatch.setattr(dataset, '_load_hdf5_data', missing)
    with pytest.raises(RuntimeError, match='Requested WorldLens frames missing'):
        dataset[(0, 4)]


def test_workers_preserve_worldlens_paths(episode_root):
    loader = torch.utils.data.DataLoader(make_dataset(episode_root), batch_sampler=[[(0, 4), (1, 4)]],
                                         num_workers=2, collate_fn=collate_fn)
    batch = next(iter(loader))
    assert len(batch['evolution_pixel_values']) == 2
    assert len(batch['same_episode_negative_pixel_values']) == 2


def test_frozen_frame_extraction_preserves_path_boundaries():
    class Vision(nn.Module):
        def forward(self, pixel_values, **kwargs):
            assert not torch.is_grad_enabled()
            return SimpleNamespace(hidden_states=[pixel_values])
    wrapper = VLAWrapper.__new__(VLAWrapper)
    nn.Module.__init__(wrapper)
    wrapper.device = 'cpu'
    wrapper.dtype = torch.float32
    wrapper.vision_encode_batch_size = 3
    wrapper.worldlens_target_layer = 0
    wrapper.num_register_tokens = 1
    wrapper.vision_encoder = Vision()
    images = [torch.randn(n, 7, 16, requires_grad=True) for n in (2, 5, 17)]
    for image, path in zip(images, wrapper.get_evolution_feature_paths(images)):
        assert not path.requires_grad
        torch.testing.assert_close(path, image[:, 2:])


def test_wrapper_train_keeps_frozen_dino_in_eval_mode():
    wrapper = VLAWrapper.__new__(VLAWrapper)
    nn.Module.__init__(wrapper)
    wrapper.vision_encoder = nn.Sequential(nn.Dropout(0.5), nn.Linear(2, 2))
    wrapper.action_model = nn.Linear(2, 2)
    for parameter in wrapper.vision_encoder.parameters():
        parameter.requires_grad = False
    wrapper.train()
    assert wrapper.action_model.training
    assert not wrapper.vision_encoder.training


def test_health_monitor_rejects_silent_disablement():
    monitor = WorldLensHealthMonitor(True, max_empty_batches=3)
    for _ in range(2):
        monitor.check({}, {'worldlens_sample_count': 0})
    with pytest.raises(RuntimeError, match='no supervision'):
        monitor.check({}, {'worldlens_sample_count': 0})
    batch = {'evolution_pixel_values': [torch.ones(2)]}
    with pytest.raises(RuntimeError, match='dropped supervision'):
        WorldLensHealthMonitor(True).check(batch, {'worldlens_sample_count': 0})
    good = {'worldlens_sample_count': 1, 'worldlens_scored_anchor_count': 1,
            'worldlens_no_negative_anchor_count': 0, 'loss_worldlens': 1.}
    with pytest.raises(RuntimeError, match='autograd'):
        WorldLensHealthMonitor(True).check(batch, {**good, '_loss_worldlens_tensor': torch.tensor(1.)})
    with pytest.raises(RuntimeError, match='accounting'):
        WorldLensHealthMonitor(True).check(batch, {**good, 'worldlens_no_negative_anchor_count': 1})
    monitor.check(batch, {**good, '_loss_worldlens_tensor': torch.tensor(1., requires_grad=True)})
    assert monitor.empty_batches == 0


# ----------------------------------------------------------------------------- geometry

@pytest.mark.parametrize('scale', [1, 2, 4, 8, 16])
@pytest.mark.parametrize('amplitude', [1e-4, 1.0, 1e4])
def test_graded_signature_is_finite_bounded_and_differentiable(scale, amplitude):
    increments = (amplitude * torch.randn(scale, 5)).requires_grad_()
    signature, stats = graded_soft_logsignature(*raw_logsignature_levels(increments), scale)
    assert signature.shape == (5 + 10,) and torch.isfinite(signature).all()
    assert signature.norm() <= math.sqrt(2) + 1e-5
    if scale == 1:
        assert stats['level2_calibrated_norm'] == 0
    signature.square().sum().backward()
    assert torch.isfinite(increments.grad).all()


@pytest.mark.parametrize('rho', [0.0, -1.0, float('inf'), float('nan')])
def test_graded_rejects_invalid_rho(rho):
    with pytest.raises(ValueError, match='rho'):
        graded_soft_logsignature(torch.ones(2), torch.ones(1), 2, rho=rho)


def test_depth_two_logsignature_levels_and_order():
    path = torch.tensor([[1., 0.], [0., 1.]])
    one, two = raw_logsignature_levels(path)
    torch.testing.assert_close(one, torch.tensor([1., 1.]))
    torch.testing.assert_close(two, torch.tensor([0.5]))
    torch.testing.assert_close(raw_logsignature_levels(path.flip(0))[1], torch.tensor([-0.5]))


def test_neg_l2_score_broadcasts_in_fp32():
    action = torch.randn(7, dtype=torch.bfloat16)
    world = torch.randn(3, 7, dtype=torch.bfloat16)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        scores = worldlens_signature_score(action, world)
    assert scores.dtype == torch.float32 and scores.shape == (3,)
    torch.testing.assert_close(scores, -(action.float() - world.float()).square().sum(-1))
    assert worldlens_signature_score(action, action.expand(3, -1))[0] == 0


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_world_state_queries_telescope(dtype):
    torch.manual_seed(61)
    encoder = small_model().to(dtype=dtype).worldlens_world_encoder
    features = torch.randn(17, 5, 16).to(dtype)
    features[4] = features[3]
    features[-1] = features[0]
    states = encoder(features)
    assert states.shape == (17, 128) and states.dtype == torch.float32
    increments = states[1:] - states[:-1]
    torch.testing.assert_close(increments[3], torch.zeros(128), atol=1e-6, rtol=0)
    torch.testing.assert_close(increments.sum(0), torch.zeros(128), atol=1e-6, rtol=0)
    increments.square().sum().backward()
    for name in ('query_embed', 'input_proj.weight', 'output_proj.weight'):
        grad = dict(encoder.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.norm() > 0


# ----------------------------------------------------------------------------- objective

def test_cross_episode_candidates_are_unique_same_scale_paths():
    uids = ['/task_a/clean/episode0', '/task_a/clean/episode0',
            '/task_a/clean/episode1', '/task_b/clean/episode0',
            '/task_b/clean/episode0', '/task_b/clean/episode0', '/task_c/random/episode0']
    starts = [0, 16, 0, 0, 0, 12, 0]
    scales = [4, 4, 4, 4, 4, 4, 8]
    rows = sample_cross_episode_indices(uids, starts, scales)
    assert set(rows[0]) == {2, 3, 5}  # same task allowed, duplicate path omitted
    assert rows[6] == []
    for i, row in enumerate(rows):
        keys = [(uids[j], starts[j], scales[j]) for j in row]
        assert len(keys) == len(set(keys)) <= 4
        assert all(uids[j] != uids[i] and scales[j] == scales[i] for j in row)
    many = [f'/task/episode{i}' for i in range(9)]
    assert all(len(row) == 4 for row in sample_cross_episode_indices(many, [0] * 9, [16] * 9))


@pytest.mark.parametrize('scale', [1, 2, 4, 8, 16])
def test_loss_matches_per_path_reference_and_backpropagates(scale, monkeypatch):
    torch.manual_seed(712)
    model = small_model()
    kw = loss_inputs((scale,) * 9, (1, 1, 1, 1, 0, 1, 1, 1, 1), ['task_a'] * 5 + ['task_b'] * 4)
    captured = capture(model, monkeypatch)
    calls = []
    handle = model.worldlens_world_encoder.register_forward_hook(lambda *args: calls.append(1))
    loss, info = model.compute_worldlens_loss(**kw)
    handle.remove()
    # Positives in one pass, all same-episode paths in one more; cross candidates reuse positives.
    assert len(calls) == 2 and info['episode_balanced_world_path_count'] == 9 + 8
    assert captured['logits'].shape == (9, 6)
    torch.testing.assert_close(loss, reference_loss(model, kw, captured['cross_indices']), rtol=1e-5, atol=1e-6)
    loss.backward()
    assert kw['action_hidden'].grad[:, 0].count_nonzero() == 0  # h_0 never participates
    assert kw['action_hidden'].grad.norm() > 0
    for branch in (model.worldlens_world_encoder, model.worldlens_action_projector):
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in branch.parameters())


def test_four_plus_four_candidates_give_nine_logits(monkeypatch):
    model = small_model()
    captured = capture(model, monkeypatch)
    loss, info = model.compute_worldlens_loss(**loss_inputs((2,) * 9, (4,) * 9))
    assert captured['logits'].shape == (9, 9) and torch.isfinite(captured['logits']).all()
    assert info['same_episode_negative_count'] == info['cross_episode_negative_count'] == 4
    torch.testing.assert_close(loss, F.cross_entropy(captured['logits'] / .07, torch.zeros(9, dtype=torch.long)))


def test_anchors_without_candidates_keep_positives_and_report_accounting():
    model = small_model()
    kw = loss_inputs((4, 8), (0, 0))  # different scales -> no cross candidates either
    loss, info = model.compute_worldlens_loss(**kw)
    assert loss.item() == 0 and loss.requires_grad
    assert info['worldlens_sample_count'] == 2 and info['worldlens_scored_anchor_count'] == 0
    assert info['worldlens_no_negative_anchor_count'] == 2
    assert math.isnan(info['candidate_acc'])


def test_zero_candidates_leave_policy_flow_and_future_loss_unchanged():
    model = small_model()
    model.future_feat_decoder = nn.Linear(32, 16)
    common = dict(model=model, x1=torch.randn(4, 17, 14), dino_features_list=[torch.randn(4, 5, 16)],
                  qpos_history=torch.randn(4, 1, 2), use_future_feat=True, lambda_future_feat=.5)
    with torch.no_grad():
        shape = model(torch.ones(4), noisy_actions=common['x1'], dino_features_list=common['dino_features_list'],
                      qpos_history=common['qpos_history'])['cond_tokens'].shape
    common['future_feat_target'] = torch.randn(shape[0], shape[1], 16)
    kw = loss_inputs((2, 2, 2), (0, 0, 0))
    rng = torch.get_rng_state()
    base, before = calc_flow_matching_loss(**common, use_worldlens=False)
    torch.set_rng_state(rng)
    actual, after = calc_flow_matching_loss(
        **common, use_worldlens=True, lambda_worldlens=.01,
        world_feature_paths=kw['world_feature_paths'], same_episode_negative_features=[[], [], []],
        worldlens_episode_uids=['/same/episode'] * 3, worldlens_absolute_starts=kw['absolute_starts'],
        worldlens_batch_indices=kw['batch_indices'], worldlens_interval_starts=kw['interval_starts'],
        worldlens_interval_scales=kw['interval_scales'])
    assert after['worldlens_scored_anchor_count'] == 0 and after['worldlens_sample_count'] == 3
    torch.testing.assert_close(actual, base, rtol=0, atol=0)
    assert after['loss_mse'] == before['loss_mse'] and after['loss_future_feat'] == before['loss_future_feat']
    actual.backward()
    assert model.output_proj.weight.grad.norm() > 0 and model.future_feat_decoder.weight.grad.norm() > 0


@pytest.mark.parametrize('scale', [1, 2, 4, 8, 16])
def test_family_diagnostics_match_logits(scale, monkeypatch):
    torch.manual_seed(711)
    model = small_model()
    tasks = ['task_a'] * 5 + ['task_b'] * 4
    captured = capture(model, monkeypatch)
    _, info = model.compute_worldlens_loss(**loss_inputs((scale,) * 9, (1,) * 9, tasks))
    logits = captured['logits'].float()
    assert logits.shape == (9, 6) and torch.isfinite(logits).all()
    p = torch.softmax(logits / .07, dim=1)
    assert info['same_episode_mass_fraction'] == pytest.approx((p[:, 1].sum() / p[:, 1:].sum()).item(), rel=1e-5)
    assert info['same_episode_mass_uniform'] == pytest.approx(0.2)
    hardest = (logits[:, 1] > logits[:, 2:].max(1).values).float().mean().item()
    assert info['hardest_is_same_episode'] == pytest.approx(hardest)
    assert info[f'hardest_is_same_episode_s{scale}'] == pytest.approx(hardest)
    assert info['same_episode_acc'] == pytest.approx((logits[:, 0] > logits[:, 1]).float().mean().item())
    assert info['cross_episode_acc'] == pytest.approx(
        (logits[:, 0] > logits[:, 2:].max(1).values).float().mean().item())
    same_task = [[tasks[j] == tasks[i] for j in row] for i, row in enumerate(captured['cross_indices'])]
    assert info['same_task_cross_fraction'] == pytest.approx(sum(map(sum, same_task)) / sum(map(len, same_task)))
    for key in ('positive_probability', 'same_task_cross_acc', 'cross_task_cross_acc',
                'same_episode_probability_per_candidate', 'cross_episode_probability_per_candidate'):
        assert math.isfinite(info[key])


def test_band_accuracy_diagnostics_match_logits(monkeypatch):
    torch.manual_seed(713)
    model = small_model()
    captured = capture(model, monkeypatch)
    ratios = [[2.5], [3.0], [5.0], [6.0], [7.5], [9.0], [20.0], [2.0], [40.0]]
    _, info = model.compute_worldlens_loss(**loss_inputs((4,) * 9, (1,) * 9), same_episode_distance_ratios=ratios)
    wins = (captured['logits'][:, 0] > captured['logits'][:, 1]).float()
    for name, rows in (('near', [0, 1, 7]), ('mid', [2, 3, 4]), ('far', [5, 6, 8])):
        assert info[f'same_episode_acc_{name}'] == pytest.approx(wins[rows].mean().item())
        assert info[f'same_episode_band_fraction_{name}'] == pytest.approx(1 / 3)


def test_policy_forward_does_not_execute_worldlens_branch():
    model = small_model(action_len=4).eval()
    calls = []
    hooks = [module.register_forward_hook(lambda *_: calls.append(1))
             for module in (model.worldlens_world_encoder, model.worldlens_action_projector)]
    with torch.no_grad():
        outputs = model(t=torch.rand(2), noisy_actions=torch.randn(2, 4, 14),
                        qpos_history=torch.randn(2, 1, 2), dino_features_list=[torch.randn(2, 5, 16)])
    for hook in hooks:
        hook.remove()
    assert outputs['final_pred'].shape == (2, 4, 14) and calls == []


# ----------------------------------------------------------------------------- training utilities

def test_qformer_lr_scale_is_preserved_over_full_cosine_schedule():
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.policy = nn.Linear(3, 3)
            self.worldlens_world_encoder = nn.Linear(3, 3)

    model = TinyModel()
    optimizer, scheduler, qformer_parameters, qformer_group_index = build_optimizer_and_scheduler(
        model, lr=2e-4, lr_min=5e-5, betas=(0.9, 0.99), weight_decay=0.01, total_steps=10, qformer_lr_scale=0.25)
    assert qformer_group_index == 1
    assert {id(p) for p in qformer_parameters} == {id(p) for p in model.worldlens_world_encoder.parameters()}
    for _ in range(10):
        optimizer.step()
        scheduler.step()
        assert math.isclose(optimizer.param_groups[1]['lr'], 0.25 * optimizer.param_groups[0]['lr'], rel_tol=1e-12)
    assert math.isclose(optimizer.param_groups[0]['lr'], 5e-5, rel_tol=1e-12)


def test_exact_parameter_update_diagnostics():
    parameter = nn.Parameter(torch.tensor([3.0, 4.0]))
    before = snapshot_parameters([parameter])
    with torch.no_grad():
        parameter.add_(torch.tensor([0.3, 0.4]))
    result = parameter_update_diagnostics([parameter], before)
    assert math.isclose(result['param_norm'], 5.0, rel_tol=1e-6)
    assert math.isclose(result['update_norm'], 0.5, rel_tol=1e-6)
    assert math.isclose(result['update_ratio'], 0.1, rel_tol=1e-6)
    assert math.isclose(result['changed_element_fraction'], 1.0)


def test_worldlens_weight_warms_up_then_stays_constant():
    assert compute_worldlens_weight(1, 0.01, 8) == (0.00125, 0)
    assert compute_worldlens_weight(8, 0.01, 8) == (0.01, 0)
    assert compute_worldlens_weight(9, 0.01, 8) == (0.01, 1)
    assert compute_worldlens_weight(10 ** 6, 0.01, 8) == (0.01, 1)
    assert compute_worldlens_weight(1, 0.01, 0) == (0.01, 1)
    with pytest.raises(ValueError):
        compute_worldlens_weight(0, 0.01, 8)


def test_shared_gradient_diagnostics_are_correct_and_do_not_write_grads():
    shared = nn.Parameter(torch.tensor([1.0, 2.0]))
    base_only = nn.Parameter(torch.tensor([3.0]))
    worldlens_only = nn.Parameter(torch.tensor([4.0]))
    loss_base = shared.square().sum() + base_only.square().sum()
    loss_worldlens = -shared.square().sum() + worldlens_only.square().sum()
    diagnostics = compute_shared_gradient_diagnostics(
        loss_base, loss_worldlens, [shared, base_only, worldlens_only], worldlens_weight=0.01,
        parameter_groups={'pair': [shared], 'base_only': [base_only]})
    assert math.isclose(diagnostics['grad_cos_shared'], -1.0, abs_tol=1e-6)
    assert math.isclose(diagnostics['weighted_grad_ratio'], 0.01, rel_tol=1e-6)
    assert math.isclose(diagnostics['grad_cos_pair'], -1.0, abs_tol=1e-6)
    assert diagnostics['grad_norm_base_base_only'] > 0 and diagnostics['grad_norm_worldlens_base_only'] == 0
    assert math.isnan(diagnostics['grad_cos_base_only'])
    assert all(parameter.grad is None for parameter in (shared, base_only, worldlens_only))


def test_gradient_diagnostic_schedule_and_nan_csv_defaults(tmp_path):
    assert not should_run_worldlens_grad_diagnostics(199, True, 200)
    assert should_run_worldlens_grad_diagnostics(200, True, 200)
    assert not should_run_worldlens_grad_diagnostics(200, False, 200)
    assert not should_run_worldlens_grad_diagnostics(200, True, 0)
    logger = LossLogger(str(tmp_path))
    logger.log(1, 1, 1, 0.5, {})
    with Path(logger.log_file).open() as handle:
        row = next(csv.DictReader(handle))
    assert math.isnan(float(row['Grad_Cos_Shared'])) and math.isnan(float(row['Grad_Cos_B9_10']))
    assert math.isnan(float(row['Candidate_Acc'])) and math.isnan(float(row['Same_Episode_Acc']))
    assert float(row['Lambda_WorldLens_Ratio']) == 0.0 and int(row['WorldLens_Weight_Phase']) == 0
    assert len({header for header, _, _ in LossLogger.METRICS}) == len(LossLogger.METRICS)


def test_layer_gradient_groups_match_twelve_block_architecture():
    model = small_model(depth=12, action_len=4)
    groups = build_worldlens_gradient_parameter_groups(model)
    assert all(groups[name] for name in ('input', 'b1_4', 'b5_8', 'b9_10', 'b11_12'))
    assert {id(p) for p in model.blocks[10].parameters()} <= {id(p) for p in groups['b11_12']}
