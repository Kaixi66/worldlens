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
        if use_worldlens:
            logger.info(
                f"WorldLens ENABLED: dino_target_layer={worldlens_cfg.get('dino_target_layer', -4)}, "
                f"residual_dim={worldlens_cfg.get('residual_dim', 128)}, "
                f"queries={qformer_cfg.get('num_queries', 8)}, rho={worldlens_cfg.get('signature_rho', 1.0)}")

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
            worldlens_residual_dim=int(worldlens_cfg.get('residual_dim', 128)) if worldlens_cfg else 128,
            worldlens_query_dim=int(qformer_cfg.get('query_dim', 16)) if qformer_cfg else 16,
            worldlens_qformer_hidden_dim=int(qformer_cfg.get('hidden_dim', 256)) if qformer_cfg else 256,
            worldlens_qformer_num_queries=int(qformer_cfg.get('num_queries', 8)) if qformer_cfg else 8,
            worldlens_qformer_num_layers=int(qformer_cfg.get('num_layers', 2)) if qformer_cfg else 2,
            worldlens_qformer_num_heads=int(qformer_cfg.get('num_heads', 4)) if qformer_cfg else 4,
            worldlens_signature_rho=float(worldlens_cfg.get('signature_rho', 1.0)) if worldlens_cfg else 1.0,
            worldlens_num_cross_episode_negatives=int(
                config.training.get('worldlens_num_cross_episode_negatives', 4)),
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
    def get_vision_features(self, pixel_values):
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

        # 4c. WorldLens paths: positives + same-episode negatives, encoded by the frozen DINO in
        # one pass. Gradients start at the trainable world Q-Former.
        world_features = None
        same_episode_features = None
        same_episode_distance_ratios = None
        if self.use_worldlens and batch.get('evolution_pixel_values') is not None:
            positive_paths = batch['evolution_pixel_values']
            negative_groups = batch.get('same_episode_negative_pixel_values')
            if negative_groups is None or len(negative_groups) != len(positive_paths):
                raise ValueError('WorldLens requires one ragged same-episode negative list per positive')
            scales = batch['evolution_scales'].tolist()
            all_features = self.get_evolution_feature_paths(
                positive_paths + [path for group in negative_groups for path in group])
            world_features = all_features[:len(positive_paths)]
            same_episode_features = []
            offset = len(positive_paths)
            for group, scale in zip(negative_groups, scales):
                features = all_features[offset:offset + len(group)]
                if any(path.shape[0] != scale + 1 for path in features):
                    raise ValueError('Invalid same-episode negative feature length')
                same_episode_features.append(features)
                offset += len(group)
            for path, scale in zip(world_features, scales):
                if path.shape[0] != scale + 1:
                    raise ValueError(f"WorldLens path has {path.shape[0]} frames but scale={scale}")
            same_episode_distance_ratios = [
                [abs(int(start) - int(anchor)) / int(scale) for start in starts]
                for starts, anchor, scale in zip(
                    batch['same_episode_negative_starts'], batch['evolution_absolute_start'], scales)]

        if worldlens_weight is None:
            worldlens_weight = self.lambda_worldlens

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
            use_worldlens=self.use_worldlens,
            lambda_worldlens=worldlens_weight,
            worldlens_temperature=self.worldlens_temperature,
            world_feature_paths=world_features,
            same_episode_negative_features=same_episode_features,
            worldlens_batch_indices=batch.get('evolution_batch_indices'),
            worldlens_interval_starts=batch.get('evolution_starts'),
            worldlens_interval_scales=batch.get('evolution_scales'),
            worldlens_episode_uids=batch.get('evolution_episode_uid'),
            worldlens_absolute_starts=batch.get('evolution_absolute_start'),
            worldlens_same_episode_distance_ratios=same_episode_distance_ratios,
            action_execution_horizon=self.action_execution_horizon,
            task_names=batch.get('task_name'),
        )

        if same_episode_distance_ratios is not None:
            ratios = [ratio for row in same_episode_distance_ratios for ratio in row]
            if ratios:
                info_dic['same_episode_distance_over_l'] = sum(ratios) / len(ratios)
                info_dic['same_episode_distance_over_l_min'] = min(ratios)

        return loss, info_dic
