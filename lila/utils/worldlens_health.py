"""Fail fast when an enabled auxiliary branch stops receiving supervision."""
import math


class WorldLensHealthMonitor:
    def __init__(self, enabled, max_empty_batches=100):
        self.enabled = enabled
        self.max_empty_batches = int(max_empty_batches)
        if self.max_empty_batches < 1:
            raise ValueError('max_empty_batches must be positive')
        self.empty_batches = 0
        self.no_candidate_batches = 0

    def check(self, batch, info):
        if not self.enabled:
            return
        paths = batch.get('evolution_pixel_values')
        expected = len(paths) if paths is not None else 0
        actual = int(info.get('worldlens_sample_count', 0))
        if actual != expected:
            raise RuntimeError(f'WorldLens branch dropped supervision: dataset={expected}, loss={actual}')
        if actual:
            scored = int(info.get('worldlens_scored_anchor_count', -1))
            unavailable = int(info.get('worldlens_no_negative_anchor_count', -1))
            if not 0 <= scored <= actual or scored + unavailable != actual:
                raise RuntimeError('Invalid encoded/scored WorldLens anchor accounting')
            self.no_candidate_batches = self.no_candidate_batches + 1 if not scored else 0
            if not scored and float(info['loss_worldlens']) != 0.0:
                raise RuntimeError('No-candidate WorldLens batch must return a connected zero loss')
        if actual:
            self.empty_batches = 0
            if not math.isfinite(float(info['loss_worldlens'])):
                raise RuntimeError('WorldLens loss is non-finite')
            loss = info.get('_loss_worldlens_tensor')
            if loss is None or not loss.requires_grad:
                raise RuntimeError('WorldLens loss is disconnected from autograd')
        else:
            self.empty_batches += 1
            if self.empty_batches >= self.max_empty_batches:
                raise RuntimeError(
                    f'WorldLens enabled but no supervision for {self.empty_batches} consecutive batches; '
                    'inspect dataset sampling and collate instead of continuing base-only training')
