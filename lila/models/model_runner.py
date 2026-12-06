import torch
import torch.nn as nn
import logging
import json
from transformers import AutoModel, AutoConfig

from .vla_model_fm import VLAModel, calc_flow_matching_loss


logger = logging.getLogger(__name__)


class ModelFactory:
    """Initializes the DINOv3 vision encoder and the action prediction model"""

    @staticmethod
    def create_vision_encoder(checkpoint_path, dtype=torch.bfloat16, device="cuda"):
        """
        Load a frozen DINOv3 ViT from a local path (offline).

        Returns:
            model: DINOv3 model (eval mode, frozen)
            hidden_size: int, model hidden dimension
            num_register_tokens: int, number of register tokens (usually 4)
            patch_size: int, ViT patch size (usually 16)
        """
        logger.info(f"Loading frozen DINOv3 vision encoder from {checkpoint_path}...")

        # Read config first for metadata
        config = AutoConfig.from_pretrained(checkpoint_path, local_files_only=True)

        model = AutoModel.from_pretrained(
            checkpoint_path,
            dtype=dtype,
            local_files_only=True,
        ).to(device)

        # Freeze
        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        hidden_size = getattr(config, "hidden_size", None)
        num_register_tokens = getattr(config, "num_register_tokens", 4)
        patch_size = getattr(config, "patch_size", 16)

        if hidden_size is None:
            # fallback: infer with a dummy forward
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224, device=device, dtype=dtype)
                out = model(pixel_values=dummy)
                hidden_size = out.last_hidden_state.shape[-1]

        logger.info(
            f"DINOv3 loaded: hidden_size={hidden_size}, "
            f"num_register_tokens={num_register_tokens}, patch_size={patch_size}"
        )
        return model, hidden_size, num_register_tokens, patch_size

    @staticmethod
    def create_action_model(config, dino_hidden_size, num_dino_layers, task_cond_dim=None,
                            patch_size=16):
        """create VLAModel"""
        logger.info("Initializing VLAModel...")

        model_cfg = config.model
        ae_cfg = model_cfg.action_expert
        ve_cfg = model_cfg.vision_encoder

        # All extracted layers share the same feat_dim (DINOv3 hidden_size is uniform across layers)
        dino_feat_dims = tuple([dino_hidden_size] * num_dino_layers)

        # ---- Multi-layer feature fusion mode ----
        fusion_mode = ve_cfg.get('fusion_mode', 'per_layer')
        concat_cfg = ve_cfg.get('concat', {})
        concat_proj_type = concat_cfg.get('proj_type', 'linear') if concat_cfg else 'linear'
        concat_pre_norm = concat_cfg.get('pre_norm', True) if concat_cfg else True
        concat_out_dim = concat_cfg.get('out_dim', None) if concat_cfg else None
        if concat_out_dim is None:
            concat_out_dim = dino_hidden_size   # project down to DINO hidden_size by default

        # ---- Future feature prediction ----
        ff_cfg = model_cfg['future_feat']
        use_future_feat = ff_cfg['enabled']
        future_feat_depth = ff_cfg['num_decoder_layers']
        future_feat_heads = ff_cfg['num_heads']

        # ---- WorldLens training branch ----
        worldlens_cfg = model_cfg.get('worldlens', {})
        use_worldlens = bool(worldlens_cfg.get('enabled', False)) if worldlens_cfg else False
        qformer_cfg = worldlens_cfg.get('qformer', {}) if worldlens_cfg else {}
        world_condition_cfg = worldlens_cfg.get('world_condition', {}) if worldlens_cfg else {}
        world_condition = (world_condition_cfg.get('type', 'query_film')
                           if world_condition_cfg.get('enabled', False) else 'none')
        signature_norm_cfg = worldlens_cfg.get('signature_normalization', {}) \
            if worldlens_cfg else {}
        signature_norm_type = (
            signature_norm_cfg.get('type', 'per_level_unit')
            if signature_norm_cfg else 'per_level_unit')
        if use_worldlens:
            logger.info(
                f"WorldLens ENABLED: target_layer={worldlens_cfg.get('dino_target_layer', -4)}, "
                f"action_target_layer={worldlens_cfg.get('action_target_layer', 'final')}, "
                f"world_encoding={worldlens_cfg.get('world_encoding', 'feature_delta')}, "
                f"queries={qformer_cfg.get('num_queries', 1)}, "
                f"time_channel={worldlens_cfg.get('time_channel', True)}, "
                f"residual_dim={worldlens_cfg.get('residual_dim', 32)}, "
                f"logsig_depth={worldlens_cfg.get('logsig_depth', 2)}, "
                f"signature_normalization={signature_norm_type}, "
                f"signature_score={worldlens_cfg.get('signature_score', 'dot')}")

        # Future-frame patch token count (number of queries for dense prediction); image_size=(W,H)
        img_w, img_h = tuple(config.dataset.image_size)
        num_patches = (img_h // patch_size) * (img_w // patch_size)
        logger.info(f"Fusion mode: {fusion_mode} "
                    f"(concat_out_dim={concat_out_dim}, proj={concat_proj_type}, pre_norm={concat_pre_norm})")
        if use_future_feat:
            logger.info(f"Future-Feat Prediction ENABLED: "
                        f"num_queries(num_patches)={num_patches}, out_dim={dino_hidden_size}")

        model = VLAModel(
            action_dim=config.common.action_dim,
            proprio_dim=config.common.state_dim,
            hidden_dim=ae_cfg.hidden_size,
            action_len=config.common.action_chunk_size,
            proprio_len=config.common.proprio_len,
            depth=ae_cfg.depth,
            num_heads=ae_cfg.num_heads,
            dino_feat_dims=dino_feat_dims,
            vlm_num_queries=ae_cfg.vlm_adapter_num_queries,
            adapter_depth=ae_cfg.adapter_depth,
            num_registers=model_cfg.num_registers,
            state_inject_start=0,
            task_cond_dim=task_cond_dim,
            fusion_mode=fusion_mode,
            concat_proj_type=concat_proj_type,
            concat_pre_norm=concat_pre_norm,
            concat_out_dim=concat_out_dim,
            use_future_feat=use_future_feat,
            future_feat_num_queries=num_patches,
            future_feat_out_dim=dino_hidden_size,
            future_feat_depth=future_feat_depth,
            future_feat_heads=future_feat_heads,
            use_worldlens=use_worldlens,
            worldlens_dino_feat_dim=dino_hidden_size,
            worldlens_world_encoding=worldlens_cfg.get('world_encoding', 'feature_delta'),
            worldlens_time_channel=worldlens_cfg.get('time_channel', True),
            worldlens_world_condition=world_condition,
            worldlens_query_dim=qformer_cfg.get('query_dim', 16),
            worldlens_residual_dim=worldlens_cfg.get('residual_dim', 32) if worldlens_cfg else 32,
            worldlens_qformer_hidden_dim=qformer_cfg.get('hidden_dim', 256) if qformer_cfg else 256,
            worldlens_qformer_num_queries=qformer_cfg.get('num_queries', 1) if qformer_cfg else 1,
            worldlens_qformer_num_layers=qformer_cfg.get('num_layers', 2) if qformer_cfg else 2,
            worldlens_qformer_num_heads=qformer_cfg.get('num_heads', 4) if qformer_cfg else 4,
            worldlens_logsig_depth=worldlens_cfg.get('logsig_depth', 2) if worldlens_cfg else 2,
            worldlens_projected_third_order=bool(worldlens_cfg.get('projected_third_order', False)),
            worldlens_third_spatial_dim=int(worldlens_cfg.get('third_spatial_dim', 31)),
            worldlens_third_weight=float(worldlens_cfg.get('third_weight', 1.0)),
            worldlens_action_target_layer=worldlens_cfg.get('action_target_layer', 'final') if worldlens_cfg else 'final',
            worldlens_signature_normalization=signature_norm_type,
            worldlens_signature_rho=signature_norm_cfg.get('rho', 1.0),
            worldlens_signature_score=worldlens_cfg.get('signature_score', 'dot'),
            worldlens_scales=tuple(config.training.get(
                'worldlens_scales', [1, 2, 4, 8, 16])),
            worldlens_signature_ema_momentum=signature_norm_cfg.get(
                'ema_momentum', 0.99) if signature_norm_cfg else 0.99,
            worldlens_signature_level2_weight=signature_norm_cfg.get(
                'level2_weight', 0.5) if signature_norm_cfg else 0.5,
            worldlens_action_similarity_weighting=bool(config.training.get(
                'worldlens_action_similarity_weighting', False)),
            worldlens_batch_negative_reduction=config.training.get(
                'worldlens_batch_negative_reduction', 'sum'),
            worldlens_num_cross_episode_negatives=int(config.training.get('worldlens_num_cross_episode_negatives', 4)),
            worldlens_reuse_world_signatures=bool(config.training.get('worldlens_reuse_world_signatures', False)),
            worldlens_action_component_calibration=bool(config.training.get(
                'worldlens_action_component_calibration', False)),
            worldlens_action_similarity_min_weight=float(config.training.get(
                'worldlens_action_similarity_min_weight', 0.1)),
            worldlens_action_similarity_beta_momentum=float(config.training.get(
                'worldlens_action_similarity_beta_momentum', 0.99)),
            worldlens_action_similarity_beta_multiplier=float(config.training.get(
                'worldlens_action_similarity_beta_multiplier', 1.0)),
            worldlens_action_gripper_indices=tuple(config.training.get(
                'worldlens_action_gripper_indices', [6, 13])),
            worldlens_action_arm_state_weight=float(config.training.get(
                'worldlens_action_arm_state_weight', 0.5)),
            worldlens_action_arm_change_weight=float(config.training.get(
                'worldlens_action_arm_change_weight', 0.5)),
            worldlens_action_gripper_state_weight=float(config.training.get(
                'worldlens_action_gripper_state_weight', 0.5)),
            worldlens_action_gripper_change_weight=float(config.training.get(
                'worldlens_action_gripper_change_weight', 0.5)),
        )
        return model


class VLAWrapper(nn.Module):
    """
    VLA wrapper (DINOv3 version):
    1. Run DINOv3 on input images with output_hidden_states=True
    2. Extract multi-layer hidden states according to feat_layers, one adapter per layer
    3. Call action_model + flow matching loss
    """
    def __init__(self,
                 vision_encoder,
                 action_model,
                 time_sampler,
                 feat_layers,
                 include_cls_register,
                 num_register_tokens,
                 device,
                 dtype,
                 norm_stats_path,
                 norm_stats_key="robotwin2",
                 train_config=None,
                 future_feat_target_layer=-1,
                 worldlens_target_layer=-4,
                 vision_encode_batch_size=None,
                 ):
        super().__init__()
        self.vision_encoder = vision_encoder
        self.action_model = action_model
        self.time_sampler = time_sampler
        self.feat_layers = list(feat_layers)
        self.include_cls_register = include_cls_register
        self.num_register_tokens = num_register_tokens
        self.future_feat_target_layer = future_feat_target_layer
        self.worldlens_target_layer = worldlens_target_layer
        self.norm_stats_key = norm_stats_key
        self.vision_encode_batch_size = vision_encode_batch_size

        self.device = device
        self.dtype = dtype

        # Training-related parameters (only used during training)
        self.train_config = train_config
        if self.train_config is not None:
            self.time_mu = train_config['time_mu']
            self.time_sigma = train_config['time_sigma']
            self.use_vel_weight = train_config['use_vel_weight']
            self.vel_weight_alpha = train_config['vel_weight_alpha']
            self.vel_weight_sigma = train_config['vel_weight_sigma']
            self.use_future_feat = train_config.get('use_future_feat', False)
            self.lambda_future_feat = train_config.get('lambda_future_feat', 0.0)
            self.use_worldlens = train_config.get('use_worldlens', False)
            self.lambda_worldlens = train_config.get('lambda_worldlens', 0.0)
            self.worldlens_temperature = train_config.get('worldlens_temperature', 0.07)
            self.worldlens_order_negative = train_config.get('worldlens_order_negative', True)
            self.worldlens_negative_mode = train_config.get('worldlens_negative_mode', 'batch')
            self.worldlens_action_similarity_weighting = bool(
                train_config.get('worldlens_action_similarity_weighting', False))
            if self.worldlens_negative_mode == 'episode_balanced':
                if self.worldlens_order_negative or self.worldlens_action_similarity_weighting:
                    raise ValueError('episode_balanced requires order and action weighting disabled')
            if self.worldlens_negative_mode not in {'batch', 'paired_batch', 'episode_local', 'mixed', 'mixed_batch', 'episode_balanced'}:
                raise ValueError(
                    "worldlens_negative_mode must be 'batch', 'episode_local', "
                    "'mixed', or 'mixed_batch', got "
                    f"{self.worldlens_negative_mode}")
            self.action_execution_horizon = int(
                train_config.get('action_execution_horizon', 16))
        else:
            # Inference-mode defaults
            self.time_mu = 0.0
            self.time_sigma = 1.0
            self.use_vel_weight = False
            self.vel_weight_alpha = 0.2
            self.vel_weight_sigma = 0.01
            self.use_future_feat = False
            self.lambda_future_feat = 0.0
            self.use_worldlens = False
            self.lambda_worldlens = 0.0
            self.worldlens_temperature = 0.07
            self.worldlens_order_negative = True
            self.worldlens_negative_mode = 'batch'
            self.worldlens_action_similarity_weighting = False
            self.action_execution_horizon = 16

        logger.info(f"VLAWrapper initialized. feat_layers={self.feat_layers}, "
                    f"include_cls_register={self.include_cls_register}")

        # Load normalization stats
        self.load_norm_stats(norm_stats_path)

    def train(self, mode=True):
        """Train policy/WorldLens modules while keeping the frozen DINO deterministic."""
        super().train(mode)
        self.vision_encoder.eval()
        return self

    def load_norm_stats(self, path):
        """Read JSON and load action / state min/max for normalization"""
        logger.info(f"Loading normalization stats from {path}...")
        with open(path, 'r') as f:
            data = json.load(f)

        if self.norm_stats_key not in data:
            raise KeyError(
                f"Normalization key '{self.norm_stats_key}' is missing from {path}; "
                f"available keys: {list(data)}"
            )
        stats = data[self.norm_stats_key]
        action_stats = stats['action']
        state_stats = stats['state']

        act_min = torch.tensor(action_stats['min'], dtype=torch.float32)
        act_max = torch.tensor(action_stats['max'], dtype=torch.float32)
        self.register_buffer('action_min', act_min)
        self.register_buffer('action_max', act_max)
        logger.info(f"Loaded Action stats - Dim: {len(action_stats['min'])}")

        state_min = torch.tensor(state_stats['min'], dtype=torch.float32)
        state_max = torch.tensor(state_stats['max'], dtype=torch.float32)
        self.register_buffer('state_min', state_min)
        self.register_buffer('state_max', state_max)
        logger.info(f"Loaded State stats - Dim: {len(state_stats['min'])}")

    @torch.no_grad()
    def get_vision_features(self, pixel_values, return_worldlens_context=False):
        """
        Extract DINOv3 multi-layer hidden states.

        Args:
            pixel_values: (B, 3, H, W) or (B, C, 3, H, W), ImageNet normalized.
                With multiple cameras, each view is encoded independently and the
                resulting token sequences are concatenated along the token axis.

        Returns:
            List[Tensor(B, N, hidden_size)] with length = len(feat_layers), ordered as feat_layers.
            If include_cls_register=True, N = 1 + num_register_tokens + num_patches
            otherwise N = num_patches (the first 1 + num_register_tokens tokens are dropped)
        """
        num_cameras = None
        batch_size = pixel_values.shape[0]
        if pixel_values.dim() == 5:
            num_cameras = pixel_values.shape[1]
            pixel_values = pixel_values.flatten(0, 1)
        elif pixel_values.dim() != 4:
            raise ValueError(
                f"pixel_values must have shape (B,3,H,W) or (B,C,3,H,W), got {tuple(pixel_values.shape)}"
            )

        pixel_values = pixel_values.to(self.device, self.dtype)
        encode_bs = self.vision_encode_batch_size or pixel_values.shape[0]
        hidden_chunks = None
        context_chunks = []
        for chunk in pixel_values.split(encode_bs, dim=0):
            outputs = self.vision_encoder(
                pixel_values=chunk,
                output_hidden_states=True,
                return_dict=True,
            )
            if hidden_chunks is None:
                hidden_chunks = [[] for _ in self.feat_layers]
            for out_idx, layer_idx in enumerate(self.feat_layers):
                hidden_chunks[out_idx].append(outputs.hidden_states[layer_idx])
            if return_worldlens_context:
                # Reuse this current-observation DINO forward, patches only.
                patches = outputs.hidden_states[self.worldlens_target_layer][
                    :, 1 + self.num_register_tokens:, :]
                context_chunks.append(patches.mean(dim=1))
        # hidden_states is a tuple of length num_hidden_layers + 1:
        # [0] is the embedding output, [1..num_layers] are the transformer block outputs
        # feat_layer = -1 -> last layer
        feats_list = []
        for chunks in hidden_chunks:
            h = torch.cat(chunks, dim=0)   # (B*C, 1+R+P, D)
            if not self.include_cls_register:
                skip = 1 + self.num_register_tokens
                h = h[:, skip:, :]
            if num_cameras is not None:
                h = h.reshape(batch_size, num_cameras * h.shape[1], h.shape[2])
            feats_list.append(h)
        if return_worldlens_context:
            context = torch.cat(context_chunks, dim=0)
            if num_cameras is not None:
                # Evolution paths use the primary camera (camera_names[0]).
                context = context.reshape(batch_size, num_cameras, -1)[:, 0, :]
            return feats_list, context
        return feats_list

    @torch.no_grad()
    def get_future_target_features(self, future_pixel_values):
        """
        Extract future-frame DINO patch token features as the supervision target
        for future-feature prediction (frozen, no gradient).

        Args:
            future_pixel_values: (B, 3, H, W), ImageNet normalized

        Returns:
            Tensor(B, P, hidden_size): patch tokens only (1 CLS + R registers dropped),
            taken from layer future_feat_target_layer
        """
        future_pixel_values = future_pixel_values.to(self.device, self.dtype)
        outputs = self.vision_encoder(
            pixel_values=future_pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        h = outputs.hidden_states[self.future_feat_target_layer]   # (B, 1+R+P, D)
        skip = 1 + self.num_register_tokens
        h = h[:, skip:, :]                                          # (B, P, D) patch tokens only
        return h

    @torch.no_grad()
    def get_evolution_feature_paths(self, evolution_pixel_values):
        """Encode variable-length frame paths and return frozen per-frame DINO features.

        Args:
            evolution_pixel_values: list[(L+1, 3, H, W)]
        Returns:
            list[(L+1, num_patches, dino_hidden_size)] in the original sample order
        """
        if not evolution_pixel_values:
            return []
        frame_counts = [frames.shape[0] for frames in evolution_pixel_values]
        flat_frames = torch.cat(evolution_pixel_values, dim=0).to(self.device, self.dtype)
        encode_bs = self.vision_encode_batch_size or flat_frames.shape[0]
        feature_chunks = []
        for chunk in flat_frames.split(encode_bs, dim=0):
            outputs = self.vision_encoder(
                pixel_values=chunk,
                output_hidden_states=True,
                return_dict=True,
            )
            features = outputs.hidden_states[self.worldlens_target_layer]
            features = features[:, 1 + self.num_register_tokens:, :]
            feature_chunks.append(features)
        flat_features = torch.cat(feature_chunks, dim=0)
        paths = flat_features.split(frame_counts, dim=0)
        return list(paths)

    @torch.no_grad()
    def get_evolution_feature_differences(self, evolution_pixel_values):
        paths = self.get_evolution_feature_paths(evolution_pixel_values)
        return [path[1:] - path[:-1] for path in paths]

    def _normalize_tensor(self, x, min_val, max_val):
        min_v = min_val.to(device=x.device, dtype=x.dtype)
        max_v = max_val.to(device=x.device, dtype=x.dtype)

        denominator = max_v - min_v
        denominator[denominator < 1e-6] = 1.0

        norm_x = 2 * (x - min_v) / denominator - 1
        return norm_x

    def normalize_action(self, action):
        return self._normalize_tensor(action, self.action_min, self.action_max)

    def normalize_state(self, state):
        return self._normalize_tensor(state, self.state_min, self.state_max)

    def denormalize_action(self, norm_action):
        action_min = self.action_min.to(device=norm_action.device, dtype=norm_action.dtype)
        action_max = self.action_max.to(device=norm_action.device, dtype=norm_action.dtype)

        denominator = action_max - action_min
        denominator[denominator < 1e-6] = 1.0

        action = (norm_action + 1) / 2 * denominator + action_min
        return action

    def forward(self, batch, worldlens_weight=None):
        """Forward pass and loss computation"""
        # 1. Vision features (multi-layer DINO)
        pixel_values = batch['pixel_values']      # (B, 3, H, W)
        worldlens_context = None
        if self.use_worldlens and getattr(self.action_model, 'worldlens_world_condition', 'none') == 'query_film':
            dino_features_list, worldlens_context = self.get_vision_features(
                pixel_values, return_worldlens_context=True)
        else:
            dino_features_list = self.get_vision_features(pixel_values)

        # 2. Action / State preparation
        x1_raw = batch['action_sequence'].to(self.device, self.dtype)
        qpos_raw = batch['state'].to(self.device, self.dtype)

        if qpos_raw.dim() == 2:
            qpos_raw = qpos_raw.unsqueeze(1)

        # 3. Normalize
        x1 = self.normalize_action(x1_raw)
        qpos = self.normalize_state(qpos_raw)
        # Align state sequence with proprio_len (history_len=1 when state_indices=[0], qpos_history=qpos)
        qpos_history = qpos

        # 4. Task condition vector
        task_cond = None
        if batch.get('task_cond') is not None:
            task_cond = batch['task_cond'].to(self.device, self.dtype)

        # 4b. Future feature target (future-frame patch features from the frozen DINO)
        future_feat_target = None
        if self.use_future_feat and batch.get('future_pixel_values') is not None:
            future_feat_target = self.get_future_target_features(batch['future_pixel_values'])

        # 4c. Multi-scale world evolution targets. DINO stays frozen/no-grad;
        # gradients start at the trainable World Residual Q-Former.
        state_mode = getattr(self.action_model, 'worldlens_world_encoding', 'feature_delta') == 'state_delta'
        extract_features = (self.get_evolution_feature_paths if state_mode
                            else self.get_evolution_feature_differences)
        world_features = None
        local_features = None
        far_features = None
        same_episode_features = None
        cross_scale_extension_features = None
        temporal_negative_actions_raw = None
        temporal_negative_actions_normalized = None
        far_negative_actions_raw = None
        far_negative_actions_normalized = None
        if self.use_worldlens and batch.get('evolution_pixel_values') is not None:
            positive_paths = batch['evolution_pixel_values']
            temporal_negative_paths = batch.get('temporal_negative_pixel_values')
            far_negative_paths = batch.get('far_negative_pixel_values')
            if self.worldlens_negative_mode == 'episode_balanced':
                if temporal_negative_paths is not None or far_negative_paths is not None:
                    raise ValueError('episode_balanced must not receive old local/far paths')
                negative_groups = batch.get('same_episode_negative_pixel_values')
                if negative_groups is None or len(negative_groups) != len(positive_paths):
                    raise ValueError('episode_balanced requires one ragged negative list per positive')
                # collate_fn always emits this key (all None when cross-scale is off);
                # only treat it as input when the sampler actually enabled "extend".
                extend_enabled = any('extend' in (item or {}) for item in batch.get('cross_scale_status') or [])
                extensions = (batch.get('cross_scale_extension_pixel_values') or []) if extend_enabled else []
                extension_paths = [path for path in extensions if path is not None]
                all_features = extract_features(
                    positive_paths + [path for group in negative_groups for path in group] + extension_paths)
                if extension_paths:
                    extension_iter = iter(all_features[len(all_features) - len(extension_paths):])
                    cross_scale_extension_features = [
                        next(extension_iter) if path is not None else None for path in extensions]
                    all_features = all_features[:len(all_features) - len(extension_paths)]
                elif extensions:
                    cross_scale_extension_features = [None] * len(extensions)
                world_features = all_features[:len(positive_paths)]
                same_episode_features = []
                offset = len(positive_paths)
                for group, scale in zip(negative_groups, batch['evolution_scales'].tolist()):
                    features = all_features[offset:offset + len(group)]
                    if any(path.shape[0] != scale + int(state_mode) for path in features):
                        raise ValueError('Invalid same-episode negative feature length')
                    same_episode_features.append(features)
                    offset += len(group)
            elif self.worldlens_negative_mode in {'episode_local', 'mixed', 'mixed_batch'}:
                if temporal_negative_paths is None:
                    raise ValueError(
                        f"{self.worldlens_negative_mode} WorldLens requires one local-negative path "
                        "for every positive path")
                if self.worldlens_negative_mode in {'mixed', 'mixed_batch'} and far_negative_paths is None:
                    raise ValueError(
                        "mixed WorldLens requires one far-negative path for every positive path")
                if self.worldlens_action_similarity_weighting:
                    temporal_negative_actions_raw = [
                        path.to(self.device, self.dtype)
                        for path in batch.get('temporal_negative_actions') or []]
                    far_negative_actions_raw = [
                        path.to(self.device, self.dtype)
                        for path in batch.get('far_negative_actions') or []]
                    if (len(temporal_negative_actions_raw) != len(positive_paths)
                            or len(far_negative_actions_raw) != len(positive_paths)):
                        raise ValueError(
                            "V5 action weighting requires local/far raw action paths")
                    temporal_negative_actions_normalized = [
                        self.normalize_action(path)
                        for path in temporal_negative_actions_raw]
                    far_negative_actions_normalized = [
                        self.normalize_action(path) for path in far_negative_actions_raw]
                all_paths = positive_paths + temporal_negative_paths
                if far_negative_paths is not None:
                    all_paths += far_negative_paths
                all_features = extract_features(
                    all_paths)
                positive_count = len(positive_paths)
                world_features = all_features[:positive_count]
                local_features = all_features[
                    positive_count:2 * positive_count]
                if far_negative_paths is not None:
                    far_features = all_features[
                        2 * positive_count:]
            else:
                if temporal_negative_paths is not None or far_negative_paths is not None:
                    raise ValueError(
                        "batch WorldLens mode received unexpected paired-negative paths")
                world_features = extract_features(
                    positive_paths)
            for differences, scale in zip(
                    world_features, batch['evolution_scales'].tolist()):
                if differences.shape[0] != scale + int(state_mode):
                    raise ValueError(
                        f"WorldLens path has {differences.shape[0]} transitions but scale={scale}")
            if local_features is not None:
                for differences, scale in zip(
                        local_features,
                        batch['evolution_scales'].tolist()):
                    if differences.shape[0] != scale + int(state_mode):
                        raise ValueError(
                            "WorldLens temporal-negative path has "
                            f"{differences.shape[0]} transitions but scale={scale}")
            if far_features is not None:
                for differences, scale in zip(
                        far_features,
                        batch['evolution_scales'].tolist()):
                    if differences.shape[0] != scale + int(state_mode):
                        raise ValueError(
                            "WorldLens far-negative path has "
                            f"{differences.shape[0]} transitions but scale={scale}")

        if worldlens_weight is None:
            worldlens_weight = self.lambda_worldlens

        same_episode_distance_ratios = None
        if (self.use_worldlens and self.worldlens_negative_mode == 'episode_balanced'
                and batch.get('same_episode_negative_starts') is not None):
            same_episode_distance_ratios = [
                [abs(int(start) - int(anchor)) / int(scale) for start in starts]
                for starts, anchor, scale in zip(
                    batch['same_episode_negative_starts'],
                    batch['evolution_absolute_start'],
                    batch['evolution_scales'].tolist())]

        # 5. Flow Matching Loss
        loss, info_dic = calc_flow_matching_loss(
            self.action_model,
            x1=x1,
            dino_features_list=dino_features_list,
            qpos_history=qpos_history,
            task_cond=task_cond,
            time_sampler=self.time_sampler,
            time_mu=self.time_mu,
            time_sigma=self.time_sigma,
            use_velocity_weighting=self.use_vel_weight,
            alpha=self.vel_weight_alpha,
            sigma=self.vel_weight_sigma,
            future_feat_target=future_feat_target,
            use_future_feat=self.use_future_feat,
            lambda_future_feat=self.lambda_future_feat,
            world_feature_differences=None if state_mode else world_features,
            temporal_negative_feature_differences=None if state_mode else local_features,
            far_negative_feature_differences=None if state_mode else far_features,
            world_feature_paths=world_features if state_mode else None,
            temporal_negative_feature_paths=local_features if state_mode else None,
            far_negative_feature_paths=far_features if state_mode else None,
            worldlens_batch_indices=batch.get('evolution_batch_indices'),
            worldlens_context=worldlens_context,
            same_episode_negative_features=same_episode_features,
            worldlens_episode_uids=batch.get('evolution_episode_uid'),
            worldlens_same_episode_distance_ratios=same_episode_distance_ratios,
            worldlens_cross_scale_extension_features=cross_scale_extension_features,
            worldlens_cross_scale_prefix_valid=(batch.get('cross_scale_prefix_valid')
                                           if batch.get('cross_scale_status') and any(batch['cross_scale_status'])
                                           and any('prefix' in (item or {}) for item in batch['cross_scale_status'])
                                           else None),
            worldlens_absolute_starts=batch.get('evolution_absolute_start'),
            worldlens_interval_starts=batch.get('evolution_starts'),
            worldlens_interval_scales=batch.get('evolution_scales'),
            use_worldlens=self.use_worldlens,
            lambda_worldlens=worldlens_weight,
            worldlens_temperature=self.worldlens_temperature,
            worldlens_order_negative=self.worldlens_order_negative,
            worldlens_negative_mode=self.worldlens_negative_mode,
            action_execution_horizon=self.action_execution_horizon,
            task_names=batch.get('task_name'),
            normalized_actions=x1,
            raw_actions=x1_raw,
            temporal_negative_normalized_actions=(
                temporal_negative_actions_normalized),
            temporal_negative_raw_actions=temporal_negative_actions_raw,
            far_negative_normalized_actions=far_negative_actions_normalized,
            far_negative_raw_actions=far_negative_actions_raw,
        )

        if (self.use_worldlens and self.worldlens_negative_mode == 'episode_balanced'
                and batch.get('same_episode_negative_starts') is not None):
            ratios = [abs(int(start) - int(anchor)) / int(scale)
                      for starts, anchor, scale in zip(
                          batch['same_episode_negative_starts'],
                          batch['evolution_absolute_start'],
                          batch['evolution_scales'].tolist())
                      for start in starts]
            if ratios:
                info_dic['same_episode_distance_over_l'] = sum(ratios) / len(ratios)
                info_dic['same_episode_distance_over_l_min'] = min(ratios)
            statuses = [item for item in (batch.get('cross_scale_status') or []) if item]
            for variant in ('extend', 'prefix'):
                values = [item[variant] for item in statuses if variant in item]
                for reason in ('ok', 'static', 'boundary', 'too_short'):
                    if values:
                        info_dic[f'cross_scale_{variant}_{reason}'] = sum(v == reason for v in values) / len(values)
            sampling = [item for item in (batch.get('same_episode_sampling_info') or []) if item]
            if sampling:
                # near_filtered sampler: which band supplied the negative, how many
                # behaviourally identical candidates were rejected first.
                for index, name in enumerate(('near', 'mid', 'far')):
                    info_dic[f'same_episode_sampled_{name}'] = sum(
                        item['band'] == index for item in sampling) / len(sampling)
                info_dic['same_episode_sampled_none'] = sum(item['band'] < 0 for item in sampling) / len(sampling)
                info_dic['same_episode_rejected_fraction'] = (
                    sum(item['rejected'] for item in sampling) / max(sum(item['checked'] for item in sampling), 1))
                chosen = [item['action_rel'] for item in sampling if item['band'] >= 0]
                if chosen:
                    info_dic['same_episode_action_rel'] = sum(chosen) / len(chosen)
        if self.use_worldlens and self.worldlens_negative_mode in {'episode_local', 'mixed', 'mixed_batch'}:
            distances = batch.get('temporal_negative_distances')
            scales = batch.get('evolution_scales')
            fallbacks = batch.get('temporal_negative_local_fallbacks')
            dropped = batch.get('worldlens_pair_dropped')
            if distances is not None and scales is not None:
                info_dic['negative_distance_over_l'] = (
                    distances.float() / scales.float()).mean().item()
            if fallbacks is not None:
                info_dic['local_negative_fallback_rate'] = (
                    fallbacks.float().mean().item())
            if dropped is not None:
                dropped_count = int(dropped.sum().item())
                selected_count = int(info_dic.get('worldlens_sample_count', 0))
                attempt_count = dropped_count + selected_count
                info_dic['dropped_pair_rate'] = (
                    dropped_count / attempt_count if attempt_count else 0.0)
            far_distances = batch.get('far_negative_distances')
            if far_distances is not None and scales is not None:
                info_dic['far_negative_distance_over_l'] = (
                    far_distances.float() / scales.float()).mean().item()

        return loss, info_dic
