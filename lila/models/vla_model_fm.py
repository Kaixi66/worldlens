import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_1d_sincos_pos_embed(embed_dim, length):
    """
    Standard Transformer SinCos positional encoding.
    Returns: (1, length, embed_dim)
    """
    if embed_dim % 2 != 0:
        raise ValueError("Embed dim must be divisible by 2")

    pos = torch.arange(length, dtype=torch.float32)
    grid = torch.arange(embed_dim // 2, dtype=torch.float32)
    omega = 1.0 / (10000 ** (grid / (embed_dim // 2)))

    out = torch.einsum('m,d->md', pos, omega)
    emb_sin = torch.sin(out)
    emb_cos = torch.cos(out)

    emb = torch.cat([emb_sin, emb_cos], dim=1)
    return emb.unsqueeze(0)


# --- Time Embedding ---
class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = emb.to(dtype=x.dtype)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class VisualFeatureAdapter(nn.Module):
    """Perceiver-style adapter: learnable queries cross-attend to vision tokens, output (B, num_queries, hidden_dim)."""
    def __init__(self, feat_dim, hidden_dim, num_queries=32, num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.num_queries = num_queries

        self.input_norm = nn.LayerNorm(feat_dim)
        self.feature_proj = nn.Linear(feat_dim, hidden_dim)

        self.query_embed = nn.Parameter(torch.randn(1, num_queries, hidden_dim))

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

    def forward(self, features):
        """
        features: (B, N, feat_dim)
        Returns: (B, num_queries, hidden_dim)
        """
        B = features.shape[0]
        memory = self.input_norm(features)
        memory = self.feature_proj(memory)
        tgt = self.query_embed.expand(B, -1, -1)
        out = self.transformer_decoder(tgt, memory)
        return out


class MultiLayerConcatFusion(nn.Module):
    """
    Multi-layer DINO feature fusion (concat mode):
      - Each layer is normalized by its own LayerNorm first (feature norms differ
        a lot across DINOv3 layers; shallow layers would be drowned out otherwise)
      - Concatenate token-wise along the feature dim -> (B, N, L*feat_dim)
      - Linear / MLP projection down to -> (B, N, out_dim)
    The output is then fed into a single VisualFeatureAdapter.
    """
    def __init__(self, feat_dim, num_layers, out_dim, proj_type="linear", pre_norm=True):
        super().__init__()
        self.num_layers = num_layers
        self.pre_norm = pre_norm
        if pre_norm:
            self.layer_norms = nn.ModuleList([nn.LayerNorm(feat_dim) for _ in range(num_layers)])

        in_dim = feat_dim * num_layers
        if proj_type == "mlp":
            self.proj = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.GELU(),
                nn.Linear(out_dim, out_dim),
            )
        elif proj_type == "linear":
            self.proj = nn.Linear(in_dim, out_dim)
        else:
            raise ValueError(f"Unsupported concat proj_type: {proj_type}")

    def forward(self, feats_list):
        """feats_list: List[(B, N, feat_dim)] (all layers must share the same N)"""
        assert len(feats_list) == self.num_layers, \
            f"MultiLayerConcatFusion expects {self.num_layers} layers, got {len(feats_list)}"
        if self.pre_norm:
            feats_list = [ln(f) for ln, f in zip(self.layer_norms, feats_list)]
        x = torch.cat(feats_list, dim=-1)   # (B, N, L*feat_dim)
        return self.proj(x)                 # (B, N, out_dim)


class FutureFeatureDecoder(nn.Module):
    """
    Future-frame feature prediction decoder (Transformer):
      - Learnable query tokens as Q
      - cond tokens produced by the action head as KV (cross-attention)
      - Output projected to the target feature dim (= DINO hidden_size), supervised
        against future-frame patch features with a cosine loss

    Number of queries = number of future-frame patch tokens (dense prediction,
    one query per patch position).
    """
    def __init__(self, num_queries, hidden_dim, out_dim,
                 num_heads=4, num_layers=2, dropout=0.0):
        super().__init__()
        self.num_queries = num_queries
        self.out_dim = out_dim

        self.query_embed = nn.Parameter(torch.randn(1, num_queries, hidden_dim))
        nn.init.trunc_normal_(self.query_embed, std=0.02)

        # Normalize cond tokens before they enter cross-attention
        self.kv_norm = nn.LayerNorm(hidden_dim)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, cond_tokens):
        """
        cond_tokens: (B, M, hidden_dim) — observation tokens evolved by the DiT
        Returns: (B, num_queries, out_dim) predicted future-frame patch features
        """
        B = cond_tokens.shape[0]
        memory = self.kv_norm(cond_tokens)
        tgt = self.query_embed.expand(B, -1, -1)
        out = self.decoder(tgt, memory)
        out = self.out_proj(self.out_norm(out))
        return out


class WorldResidualEncoder(nn.Module):
    """World Q-Former: DINO patches of one frame -> ordered per-query state slots (flattened)."""

    def __init__(self, feat_dim, residual_dim, hidden_dim=256,
                 num_queries=8, num_layers=2, num_heads=4, query_dim=16):
        super().__init__()
        self.num_queries = num_queries
        self.query_dim = query_dim
        if residual_dim != num_queries * query_dim:
            raise ValueError("State latent dimension must equal num_queries * query_dim")
        self.input_norm = nn.LayerNorm(feat_dim)
        self.input_proj = nn.Linear(feat_dim, hidden_dim)
        self.query_embed = nn.Parameter(torch.empty(1, num_queries, hidden_dim))
        nn.init.trunc_normal_(self.query_embed, std=0.02)

        layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, query_dim)

    def forward(self, frame_features):
        """(frames, patches, dino_dim) -> (frames, residual_dim) world states."""
        batch_size = frame_features.shape[0]
        memory = self.input_proj(self.input_norm(frame_features))
        queries = self.query_embed.expand(batch_size, -1, -1)
        state_queries = self.output_norm(self.decoder(queries, memory))
        # Keep ordered query slots. Project and subtract in FP32 even during
        # BF16 training: small state changes should not vanish in output rounding.
        with torch.autocast(device_type=state_queries.device.type, enabled=False):
            states = F.linear(state_queries.float(), self.output_proj.weight.float(),
                              self.output_proj.bias.float())
        return states.flatten(1)


def raw_logsignature_levels(path_increments):
    """Unnormalized depth-1 and antisymmetric depth-2 log-signature levels of an (L, D) path, in FP32."""
    with torch.autocast(device_type=path_increments.device.type, enabled=False):
        increments = path_increments.float()
        level_one = increments.sum(dim=0)
        prefix = increments.cumsum(dim=0) - increments
        area = 0.5 * torch.einsum("li,lj->ij", prefix, increments)
        area = area - area.transpose(0, 1)
        upper = torch.triu_indices(
            area.shape[0], area.shape[1], offset=1, device=area.device)
        level_two = area[upper[0], upper[1]]
        return level_one, level_two


def graded_soft_logsignature(level_one, level_two, scale, rho=1.0):
    """Depth-2 log-signature with homogeneous (graded) soft normalization.

    Level k is divided by s^k with s^4 = rho^4 + |level1|^4 + |level2|^2, so the
    signature is differentiable and scale-consistent. L=1 paths have no area.
    """
    if not math.isfinite(rho) or rho <= 0:
        raise ValueError("graded_soft rho must be finite and positive")
    with torch.autocast(device_type=level_one.device.type, enabled=False):
        delta, area = level_one.float(), level_two.float()
        if int(scale) == 1:
            area = torch.zeros_like(area)
        d2 = delta.square().sum(dim=-1, keepdim=True)
        a2 = area.square().sum(dim=-1, keepdim=True)
        s2 = (rho ** 4 + d2.square() + a2).sqrt()
        one, two = delta / s2.sqrt(), area / s2
        signature = torch.cat((one, two), dim=-1)
        one_energy = one.detach().square().sum(dim=-1)
        two_energy = two.detach().square().sum(dim=-1)
        return signature, {
            "level1_calibrated_norm": one_energy.sqrt(),
            "level2_calibrated_norm": two_energy.sqrt(),
            "level2_energy_fraction": two_energy / (one_energy + two_energy).clamp_min(1e-12),
        }


def worldlens_signature_score(action, world):
    """Paired/broadcast negative squared L2 distance, summed in FP32."""
    with torch.autocast(device_type=action.device.type, enabled=False):
        return -(action.float() - world.float()).square().sum(dim=-1)


def sample_cross_episode_indices(episode_uids, absolute_starts, scales, count=4):
    """For every anchor, up to `count` unique same-scale positive paths of other episodes."""
    if not 0 <= count <= 4:
        raise ValueError("WorldLens uses 0..4 cross-episode negatives")
    if not (len(episode_uids) == len(absolute_starts) == len(scales)):
        raise ValueError("Episode metadata lengths must match positive paths")
    if any(not isinstance(uid, str) or not uid for uid in episode_uids):
        raise ValueError("episode_uid must be a nonempty globally unique identifier")
    rows = []
    for uid, scale in zip(episode_uids, scales):
        unique = {}
        for j, (other, start, other_scale) in enumerate(zip(episode_uids, absolute_starts, scales)):
            if other != uid and int(other_scale) == int(scale):
                unique.setdefault((other, int(start), int(other_scale)), j)
        candidates = list(unique.values())
        permutation = torch.randperm(len(candidates)).tolist()
        rows.append([candidates[j] for j in permutation[:count]])
    return rows


def future_feature_cosine_loss(pred, target):
    """
    Per-token cosine loss = mean(1 - cos_sim).
    pred / target: (B, M, D). Computed in float32 for numerical stability
    under bf16 training.
    """
    assert pred.shape == target.shape, \
        f"future-feat pred/target shape mismatch: {tuple(pred.shape)} vs {tuple(target.shape)} " \
        f"(check patch count: num_queries should equal the future-frame DINO patch token count)"
    pred = F.normalize(pred.float(), dim=-1)
    target = F.normalize(target.float(), dim=-1)
    cos = (pred * target).sum(dim=-1)        # (B, M)
    return (1.0 - cos).mean()


class DiTBlock(nn.Module):
    """
    DiT block with Self-Attention + MLP, conditioned via adaLN-zero on time embedding.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, dropout=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn1 = nn.MultiheadAttention(hidden_size, num_heads, dropout=dropout, batch_first=True)

        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, hidden_size)
        )

        # 6 params: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, emb_t, attn_mask=None):
        (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = \
            self.adaLN_modulation(emb_t).chunk(6, dim=1)

        # Self-Attention
        x_norm = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn1(
            x_norm, x_norm, x_norm,
            attn_mask=attn_mask,
            need_weights=False
        )[0]

        # MLP
        x_norm = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(x_norm)
        return x


class VLAModel(nn.Module):
    """
    VLA model (DINOv3 version, no language input).

    Architecture:
    1. Action / Proprio / Register / multi-layer DINO tokens are concatenated
       and processed jointly by a DiT
    2. Bi-directional self-attention (Flow Matching predicts the whole chunk in parallel)
    3. State injection: placeholder zeros are replaced once at a given layer
       (avoids signal inflation from repeated accumulation)
    4. Multi-layer DINO features: per-layer independent adapters, or a single
       adapter after concat fusion
    5. Optional future-frame feature prediction: an auxiliary decoder predicts
       future DINO patch features from the evolved observation tokens
    6. Optional WorldLens (training only): final action hidden states are matched
       against world-state paths encoded from frozen DINO features
    """
    def __init__(self,
                 action_dim=14,
                 proprio_dim=16,
                 hidden_dim=512,
                 num_heads=4,
                 depth=12,
                 action_len=32,
                 proprio_len=1,
                 num_registers=2,
                 dino_feat_dims=(1024,),     # feat_dim of each extracted layer; len = number of layers
                 vlm_num_queries=64,         # number of queries per adapter
                 adapter_depth=2,
                 state_inject_start=0,
                 task_cond_dim=None,         # task condition vector dim (DINOv3 CLS difference feature, e.g. 1024); None = disabled
                 # --- Multi-layer feature fusion mode ---
                 fusion_mode="per_layer",    # "per_layer" (independent adapter per layer) | "concat" (concat + project, single adapter)
                 concat_proj_type="linear",  # projection type in concat mode: "linear" | "mlp"
                 concat_pre_norm=True,       # apply per-layer LayerNorm before concat in concat mode
                 concat_out_dim=None,        # projection target dim in concat mode; None -> = dino_feat_dims[0]
                 # --- Future feature prediction ---
                 use_future_feat=False,
                 future_feat_num_queries=None,        # = future-frame patch token count (dense prediction)
                 future_feat_out_dim=None,            # = DINO hidden_size; None -> = dino_feat_dims[0]
                 future_feat_depth=2,
                 future_feat_heads=4,
                 # --- WorldLens (training-only auxiliary supervision) ---
                 use_worldlens=False,
                 worldlens_dino_feat_dim=None,
                 worldlens_residual_dim=128,
                 worldlens_query_dim=16,
                 worldlens_qformer_hidden_dim=256,
                 worldlens_qformer_num_queries=8,
                 worldlens_qformer_num_layers=2,
                 worldlens_qformer_num_heads=4,
                 worldlens_signature_rho=1.0,
                 worldlens_num_cross_episode_negatives=4,
                 ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.action_len = action_len
        self.proprio_len = proprio_len
        self.num_registers = num_registers
        self.state_inject_start = state_inject_start
        self.num_dino_layers = len(dino_feat_dims)
        self.use_task_cond = task_cond_dim is not None

        self.fusion_mode = fusion_mode
        assert fusion_mode in ("per_layer", "concat"), f"Unknown fusion_mode: {fusion_mode}"

        self.use_future_feat = use_future_feat
        self.use_worldlens = use_worldlens
        self.worldlens_residual_dim = worldlens_residual_dim
        self.worldlens_signature_rho = float(worldlens_signature_rho)
        if not math.isfinite(self.worldlens_signature_rho) or self.worldlens_signature_rho <= 0:
            raise ValueError("graded_soft rho must be finite and positive")
        self.worldlens_num_cross_episode_negatives = int(worldlens_num_cross_episode_negatives)
        if not 0 <= self.worldlens_num_cross_episode_negatives <= 4:
            raise ValueError("WorldLens uses 0..4 cross-episode negatives")

        # --- 1. Time Embedding ---
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

        # --- 2. Projections & PosEmb ---
        self.action_proj = nn.Linear(action_dim, hidden_dim)
        self.proprio_proj = nn.Linear(proprio_dim, hidden_dim)

        self.register_buffer('action_pos_emb', get_1d_sincos_pos_embed(hidden_dim, action_len))
        self.register_buffer('proprio_pos_emb', get_1d_sincos_pos_embed(hidden_dim, proprio_len))

        # Type embeddings: action, proprio + DINO
        # per_layer: one type emb per DINO layer; concat: a single fused DINO token set -> one type emb
        self.type_emb_action = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.type_emb_proprio = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        num_dino_type_emb = 1 if fusion_mode == "concat" else self.num_dino_layers
        self.type_emb_dino_layers = nn.ParameterList([
            nn.Parameter(torch.zeros(1, 1, hidden_dim)) for _ in range(num_dino_type_emb)
        ])

        nn.init.normal_(self.type_emb_action, std=0.02)
        nn.init.normal_(self.type_emb_proprio, std=0.02)
        for emb in self.type_emb_dino_layers:
            nn.init.normal_(emb, std=0.02)

        # --- 3. Register Tokens ---
        if self.num_registers > 0:
            self.register_tokens = nn.Parameter(torch.randn(1, num_registers, hidden_dim))
            nn.init.trunc_normal_(self.register_tokens, std=0.02)

        # --- 3b. Task Condition Token (DINOv3 CLS difference feature) ---
        # Project task_cond_dim -> hidden_dim and append as one extra token
        if self.use_task_cond:
            self.task_cond_proj = nn.Sequential(
                nn.LayerNorm(task_cond_dim),
                nn.Linear(task_cond_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.type_emb_task_cond = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            nn.init.normal_(self.type_emb_task_cond, std=0.02)

        # --- 4. DINO adapters ---
        if fusion_mode == "concat":
            # Concat + project -> single adapter
            fusion_out_dim = concat_out_dim if concat_out_dim is not None else dino_feat_dims[0]
            self.concat_fusion = MultiLayerConcatFusion(
                feat_dim=dino_feat_dims[0],
                num_layers=self.num_dino_layers,
                out_dim=fusion_out_dim,
                proj_type=concat_proj_type,
                pre_norm=concat_pre_norm,
            )
            self.dino_adapters = nn.ModuleList([
                VisualFeatureAdapter(
                    feat_dim=fusion_out_dim, hidden_dim=hidden_dim, num_queries=vlm_num_queries,
                    num_heads=num_heads, num_layers=adapter_depth, dropout=0.
                )
            ])
        else:
            # per_layer: one independent adapter per layer (NOT shared across layers)
            self.dino_adapters = nn.ModuleList([
                VisualFeatureAdapter(
                    feat_dim=feat_dim, hidden_dim=hidden_dim, num_queries=vlm_num_queries,
                    num_heads=num_heads, num_layers=adapter_depth, dropout=0.
                )
                for feat_dim in dino_feat_dims
            ])

        # --- 5. Core Transformer Blocks ---
        self.blocks = nn.ModuleList([DiTBlock(hidden_dim, num_heads) for _ in range(depth)])

        # --- 6. Output Head ---
        self.final_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.output_proj = nn.Linear(hidden_dim, action_dim)

        # --- 7. Future Feature Prediction Decoder (optional) ---
        if self.use_future_feat:
            assert future_feat_num_queries is not None, \
                "use_future_feat=True requires future_feat_num_queries (= future-frame patch token count)"
            ff_out_dim = future_feat_out_dim if future_feat_out_dim is not None else dino_feat_dims[0]
            self.future_feat_decoder = FutureFeatureDecoder(
                num_queries=future_feat_num_queries,
                hidden_dim=hidden_dim,
                out_dim=ff_out_dim,
                num_heads=future_feat_heads,
                num_layers=future_feat_depth,
            )


        # --- 8. WorldLens encoders (never called by inference) ---
        if self.use_worldlens:
            if worldlens_dino_feat_dim is None:
                raise ValueError("use_worldlens=True requires worldlens_dino_feat_dim")
            self.worldlens_world_encoder = WorldResidualEncoder(
                feat_dim=worldlens_dino_feat_dim,
                residual_dim=worldlens_residual_dim,
                query_dim=worldlens_query_dim,
                hidden_dim=worldlens_qformer_hidden_dim,
                num_queries=worldlens_qformer_num_queries,
                num_layers=worldlens_qformer_num_layers,
                num_heads=worldlens_qformer_num_heads,
            )
            # Shared across action positions and temporal scales by design.
            self.worldlens_action_projector = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, 128),
                nn.GELU(),
                nn.Linear(128, worldlens_residual_dim),
            )

    def forward(self,
                t,
                noisy_actions,
                qpos_history=None,
                dino_features_list=None,    # List[Tensor(B, N_l, feat_dim_l)], ordered as feat_layers
                task_cond=None,             # (B, task_cond_dim) task condition vector
                ):
        """
        Returns:
            final_pred: (B, action_len, action_dim) predicted velocity field
            cond_tokens: (B, M, hidden_dim) observation tokens evolved by the DiT
                (all tokens after the action tokens); used as conditioning (KV)
                for the future-feature decoder
            action_hidden: (B, action_len, hidden_dim) final-normed action tokens (WorldLens tap)
        """
        t_emb = self.time_mlp(t)

        # 1. Action / Proprio tokens
        x_action = self.action_proj(noisy_actions) + \
                   self.action_pos_emb[:, :noisy_actions.shape[1], :] + \
                   self.type_emb_action

        x_proprio_real = self.proprio_proj(qpos_history) + \
                         self.proprio_pos_emb[:, :qpos_history.shape[1], :] + \
                         self.type_emb_proprio

        # State injection: zero placeholder first, replaced once at the given layer
        x_proprio = torch.zeros_like(x_proprio_real)

        tokens_list = [x_action, x_proprio]
        proprio_start = x_action.shape[1]
        proprio_end = proprio_start + x_proprio.shape[1]

        # 2. Register Tokens
        if self.num_registers > 0:
            regs = self.register_tokens.expand(noisy_actions.shape[0], -1, -1)
            tokens_list.append(regs)

        # 2b. Task Condition Token (projected and appended as one extra token)
        if self.use_task_cond:
            assert task_cond is not None, "use_task_cond=True but task_cond was not passed to forward"
            tc = self.task_cond_proj(task_cond).unsqueeze(1)      # (B, 1, hidden_dim)
            tc = tc + self.type_emb_task_cond
            tokens_list.append(tc)

        # 3. Multi-layer DINO Feature Tokens
        #    per_layer: independent adapter per layer; concat: concat + project -> single adapter
        if dino_features_list is not None:
            assert len(dino_features_list) == self.num_dino_layers, \
                f"Expected {self.num_dino_layers} DINO feature layers, got {len(dino_features_list)}"
            if self.fusion_mode == "concat":
                fused = self.concat_fusion(dino_features_list)       # (B, N, fusion_out_dim)
                cond = self.dino_adapters[0](fused)                  # (B, Q, hidden_dim)
                tokens_list.append(cond + self.type_emb_dino_layers[0])
            else:
                for layer_idx, feats in enumerate(dino_features_list):
                    cond = self.dino_adapters[layer_idx](feats)
                    tokens_list.append(cond + self.type_emb_dino_layers[layer_idx])

        # 4. Concat all tokens
        x = torch.cat(tokens_list, dim=1)

        # 5. Transformer Blocks
        state_injected = False

        for i, block in enumerate(self.blocks):
            if i == self.state_inject_start and not state_injected:
                x[:, proprio_start:proprio_end, :] = x_proprio_real
                state_injected = True

            x = block(x, t_emb)

        # 6. Output Head
        x = self.final_norm(x)
        x_action_out = x[:, :self.action_len, :]
        final_pred = self.output_proj(x_action_out)

        # Evolved observation tokens (all tokens after the action tokens),
        # used as cond tokens for future-feature prediction
        cond_tokens = x[:, self.action_len:, :]

        return {
            "final_pred": final_pred,
            "cond_tokens": cond_tokens,
            "action_hidden": x_action_out,
        }

    def _world_signature(self, increments, scale):
        return graded_soft_logsignature(
            *raw_logsignature_levels(increments), scale, rho=self.worldlens_signature_rho)

    def compute_worldlens_loss(self, action_hidden, world_feature_paths, same_episode_negative_features,
                               batch_indices, interval_starts, interval_scales,
                               episode_uids, absolute_starts, temperature=0.07,
                               action_execution_horizon=16, task_names=None,
                               same_episode_distance_ratios=None):
        """Action-to-world InfoNCE: per anchor, 1 positive vs its same-episode and cross-episode paths.

        world_feature_paths[i]: (L+1, patches, dino_dim) frozen DINO features of anchor i's frames.
        same_episode_negative_features[i]: list of 0..4 same-shaped paths from anchor i's episode.
        Cross-episode candidates are the positive paths of other anchors at the same scale.
        """
        if not self.use_worldlens:
            raise RuntimeError("compute_worldlens_loss called while WorldLens is disabled")
        if temperature <= 0:
            raise ValueError(f"WorldLens temperature must be positive, got {temperature}")
        count = len(world_feature_paths)
        batch_indices = batch_indices.to(action_hidden.device, dtype=torch.long)
        interval_starts = interval_starts.to(action_hidden.device, dtype=torch.long)
        interval_scales = interval_scales.to(action_hidden.device, dtype=torch.long)
        if not (count == batch_indices.numel() == interval_starts.numel() == interval_scales.numel()):
            raise ValueError("WorldLens batch metadata and feature path counts do not match")
        same_paths = same_episode_negative_features
        if same_paths is None or len(same_paths) != count:
            raise ValueError("WorldLens requires a ragged same-episode list per anchor")
        if episode_uids is None or absolute_starts is None:
            raise ValueError("WorldLens requires episode_uid and absolute start metadata")
        if any(len(group) > 4 for group in same_paths):
            raise ValueError("Too many same-episode negatives")
        lengths = [int(scale) for scale in interval_scales.tolist()]

        # Positive world paths: per-frame states -> state increments.
        positive_paths = []
        for path, scale in zip(world_feature_paths, lengths):
            if path.shape[0] != scale + 1:
                raise ValueError(f"WorldLens feature path length {path.shape[0]} != {scale + 1}")
            positive_paths.append(path.to(action_hidden.device, dtype=action_hidden.dtype))
        encoded = self.worldlens_world_encoder(torch.cat(positive_paths, dim=0))
        encoded_paths = list(encoded.split([scale + 1 for scale in lengths], dim=0))
        world_residuals = [path[1:] - path[:-1] for path in encoded_paths]
        with torch.no_grad():
            state_endpoint_error = max(
                (residual.sum(0) - (state[-1] - state[0])).abs().max().item()
                for residual, state in zip(world_residuals, encoded_paths))

        # Action paths: hidden h_{r+1} aligns with the world increment Z_{r+1} - Z_r;
        # h_0 intentionally never participates in WorldLens.
        action_residuals = []
        for sample_idx, start, scale in zip(batch_indices.tolist(), interval_starts.tolist(), lengths):
            hidden_path = action_hidden[sample_idx, start + 1:start + scale + 1]
            if hidden_path.shape[0] != scale:
                raise ValueError(
                    f"WorldLens interval [{start}, {start + scale}] exceeds action chunk "
                    f"length {action_hidden.shape[1]}")
            action_residuals.append(self.worldlens_action_projector(hidden_path))

        # Depth-2 log-signatures with a 1/L time channel.
        time_channels, action_levels, world_levels = [], [], []
        action_signatures, world_signatures, action_stats, world_stats = [], [], [], []
        for action_path, world_path, scale in zip(action_residuals, world_residuals, lengths):
            time_channel = torch.full((scale, 1), 1.0 / scale, device=action_path.device, dtype=action_path.dtype)
            time_channels.append(time_channel)
            action_levels.append(raw_logsignature_levels(torch.cat((action_path, time_channel), dim=-1)))
            world_levels.append(raw_logsignature_levels(torch.cat((world_path, time_channel), dim=-1)))
        for levels_a, levels_w, scale in zip(action_levels, world_levels, lengths):
            signature, stats = graded_soft_logsignature(*levels_a, scale, rho=self.worldlens_signature_rho)
            action_signatures.append(signature)
            action_stats.append(stats)
            signature, stats = graded_soft_logsignature(*levels_w, scale, rho=self.worldlens_signature_rho)
            world_signatures.append(signature)
            world_stats.append(stats)

        # Sampling occurs exactly once, before any further computation.
        cross_indices = sample_cross_episode_indices(
            episode_uids, absolute_starts, lengths, self.worldlens_num_cross_episode_negatives)
        action = torch.stack(action_signatures)
        world = torch.stack(world_signatures)
        positive_scores = worldlens_signature_score(action, world)

        # World signatures are anchor-independent: encode all same-episode paths in one batch
        # and reuse the already-encoded positive signatures as cross-episode candidates.
        owners = [i for i, group in enumerate(same_paths) for _ in group]
        same_flat = [path for group in same_paths for path in group]
        if any(path.shape[0] != lengths[i] + 1 for i, path in zip(owners, same_flat)):
            raise ValueError("Same-episode candidate length does not match anchor scale")
        same_signatures = [[] for _ in same_paths]
        if same_flat:
            states = self.worldlens_world_encoder(torch.cat([
                path.to(device=action.device, dtype=positive_paths[0].dtype) for path in same_flat]))
            for i, path in zip(owners, states.split([path.shape[0] for path in same_flat])):
                increments = torch.cat((path[1:] - path[:-1], time_channels[i]), dim=-1)
                same_signatures[i].append(self._world_signature(increments, lengths[i])[0])

        rows, same_counts, cross_counts = [], [], []
        for i in range(count):
            same_counts.append(len(same_paths[i]))
            cross_counts.append(len(cross_indices[i]))
            candidates = same_signatures[i] + [world[j] for j in cross_indices[i]]
            if not candidates:
                rows.append(positive_scores[i:i + 1])
                continue
            negative_scores = worldlens_signature_score(action[i], torch.stack(candidates))
            rows.append(torch.cat((positive_scores[i:i + 1], negative_scores)))
        width = max(map(len, rows))
        logits = torch.stack([F.pad(row, (0, width - len(row)), value=-torch.inf) for row in rows])
        same = torch.tensor(same_counts, device=action.device)
        cross = torch.tensor(cross_counts, device=action.device)
        valid = (same + cross) > 0
        losses = torch.full_like(positive_scores, float("nan"))
        accuracy = torch.full_like(positive_scores, float("nan"))
        if valid.any():
            selected_losses = F.cross_entropy(logits[valid] / temperature,
                torch.zeros(int(valid.sum()), device=action.device, dtype=torch.long), reduction="none")
            loss = selected_losses.mean()
            losses = losses.index_copy(0, valid.nonzero().flatten(), selected_losses)
            accuracy[valid] = (logits[valid].argmax(1) == 0).float()
        else:
            # Keep the encoded positives and the action projector in the graph.
            loss = (action.sum() + world.sum()) * 0.0

        with torch.no_grad():
            diagnostics = self._worldlens_diagnostics(
                logits, positive_scores, losses, accuracy, valid, same, cross, cross_indices, lengths,
                interval_starts, action_execution_horizon, state_endpoint_error,
                action_levels, world_levels, action_stats, world_stats, action_residuals, world_residuals,
                temperature, None if task_names is None else [task_names[i] for i in batch_indices.tolist()],
                same_episode_distance_ratios)
        return loss, diagnostics

    def _worldlens_diagnostics(self, logits, positive_scores, losses, accuracy, valid, same, cross,
                               cross_indices, lengths, interval_starts, execution_horizon,
                               endpoint_error, action_levels, world_levels, action_stats, world_stats,
                               action_residuals, world_residuals, temperature, anchor_task_names,
                               same_distance_ratios):
        device = logits.device
        count, width = logits.shape

        def mean(values, mask=None):
            keep = torch.isfinite(values)
            if mask is not None:
                keep &= mask
            return values[keep].float().mean().item() if keep.any() else float("nan")

        lengths_tensor = torch.tensor(lengths, device=device)
        executed = interval_starts + lengths_tensor < execution_horizon
        all_positions = torch.cat([torch.arange(int(start) + 1, int(start) + scale + 1, device=device)
                                   for start, scale in zip(interval_starts.tolist(), lengths)])
        diagnostics = {
            "worldlens_sample_count": count,
            "worldlens_scored_anchor_count": int(valid.sum()),
            "worldlens_no_negative_anchor_count": int((~valid).sum()),
            "worldlens_no_same_episode_count": int((same == 0).sum()),
            "worldlens_no_cross_episode_count": int((cross == 0).sum()),
            "same_episode_negative_count": same.float().mean().item(),
            "cross_episode_negative_count": cross.float().mean().item(),
            "same_episode_negative_min": int(same.min()),
            "same_episode_negative_max": int(same.max()),
            "cross_episode_negative_min": int(cross.min()),
            "cross_episode_negative_max": int(cross.max()),
            "negative_candidate_count": (same + cross).float().mean().item(),
            "negative_candidate_availability": valid.float().mean().item(),
            "state_endpoint_error": endpoint_error,
            "pos_sim": positive_scores.mean().item(),
            "negative_sim": mean(logits[:, 1:]),
            "retrieval_acc": mean(accuracy), "candidate_acc": mean(accuracy),
            "worldlens_position_mean": all_positions.float().mean().item(),
            "worldlens_position_min": int(all_positions.min()),
            "worldlens_position_max": int(all_positions.max()),
            "worldlens_executed_path_ratio": executed.float().mean().item(),
            # Paths passed through the world Q-Former this step (positives included).
            "episode_balanced_world_path_count": count + int(same.sum()),
        }
        eligible = lengths_tensor >= 2
        for modality, raw, calibrated, residuals in (
                ("action", action_levels, action_stats, action_residuals),
                ("world", world_levels, world_stats, world_residuals)):
            norms = [torch.stack([level[k].norm() for level in raw]) for k in (0, 1)]
            for k in (0, 1):
                diagnostics[f"{modality}_logsig_l{k + 1}_raw_norm"] = norms[k].mean().item()
                diagnostics[f"{modality}_logsig_l{k + 1}_calibrated_norm"] = mean(torch.stack([
                    stats[f"level{k + 1}_calibrated_norm"] for stats in calibrated]))
            energy = torch.stack([stats['level2_energy_fraction'] for stats in calibrated])
            diagnostics[f"{modality}_logsig_l2_energy_fraction"] = mean(energy, eligible)
            diagnostics[f"{modality}_logsig_l2_l1_ratio"] = mean(norms[1] / norms[0].clamp_min(1e-12), eligible)
            flat = torch.cat(residuals)
            diagnostics[f"{modality}_residual_norm"] = flat.float().norm(dim=-1).mean().item()
            diagnostics[f"{modality}_residual_std"] = flat.float().std(unbiased=False).item()
        for scale in (1, 2, 4, 8, 16):
            mask = lengths_tensor == scale
            diagnostics[f"loss_s{scale}"] = mean(losses, mask)
            diagnostics[f"pos_sim_s{scale}"] = mean(positive_scores, mask)
            diagnostics[f"candidate_acc_s{scale}"] = mean(accuracy, mask)

        # Family-resolved competition: softmax shares at the logit level, not
        # parameter-gradient fractions. Uniform exchangeable candidates give
        # mass fraction = same/(same+cross) and hardest-is-same = same/(same+cross).
        columns = torch.arange(width, device=device)[None]
        same_mask = (columns >= 1) & (columns < 1 + same[:, None])
        cross_mask = (columns >= 1 + same[:, None]) & (columns < 1 + (same + cross)[:, None])
        scores = logits.float()
        probability = torch.softmax(scores / temperature, dim=1)
        positive = scores[:, 0]
        missing = torch.full_like(scores, -torch.inf)
        max_same = torch.where(same_mask, scores, missing).max(1).values
        max_cross = torch.where(cross_mask, scores, missing).max(1).values
        p_same = (probability * same_mask).sum(1)
        p_cross = (probability * cross_mask).sum(1)
        has_same, has_cross = same > 0, cross > 0
        both = has_same & has_cross

        def share(numerator, denominator, mask):
            total = denominator[mask].sum()
            return (numerator[mask].sum() / total).item() if mask.any() and total > 0 else float("nan")

        def per_candidate(mask):
            return ((probability * mask).sum() / mask.sum()).item() if mask.any() else float("nan")

        diagnostics.update({
            "positive_probability": mean(probability[:, 0], valid),
            "same_episode_probability": mean(p_same, has_same),
            "cross_episode_probability": mean(p_cross, has_cross),
            "same_episode_probability_per_candidate": per_candidate(same_mask),
            "cross_episode_probability_per_candidate": per_candidate(cross_mask),
            "same_episode_mass_fraction": share(p_same, p_same + p_cross, both),
            "same_episode_mass_uniform": share(same.float(), (same + cross).float(), both),
            "hardest_is_same_episode": mean((max_same > max_cross).float(), both),
            "same_episode_acc": mean((positive > max_same).float(), has_same),
            "cross_episode_acc": mean((positive > max_cross).float(), has_cross),
            "same_episode_margin": mean(positive - max_same, has_same),
            "cross_episode_margin": mean(positive - max_cross, has_cross),
        })
        for scale in (1, 2, 4, 8, 16):
            mask = lengths_tensor == scale
            diagnostics[f"same_episode_mass_fraction_s{scale}"] = share(p_same, p_same + p_cross, both & mask)
            diagnostics[f"hardest_is_same_episode_s{scale}"] = mean((max_same > max_cross).float(), both & mask)
            diagnostics[f"same_episode_acc_s{scale}"] = mean((positive > max_same).float(), has_same & mask)
            diagnostics[f"cross_episode_acc_s{scale}"] = mean((positive > max_cross).float(), has_cross & mask)
        if same_distance_ratios is not None:
            # Per same-episode candidate accuracy by |dt|/L band: near [2,4), mid [4,8), far >=8.
            for name, lo, hi in (("near", 2, 4), ("mid", 4, 8), ("far", 8, math.inf)):
                hits = [float(positive[i] > scores[i, 1 + k])
                        for i, ratios in enumerate(same_distance_ratios)
                        for k, ratio in enumerate(ratios[:int(same[i])]) if lo <= ratio < hi]
                diagnostics[f"same_episode_acc_{name}"] = sum(hits) / len(hits) if hits else float("nan")
                diagnostics[f"same_episode_band_fraction_{name}"] = len(hits) / max(int(same.sum()), 1)
        if anchor_task_names is not None:
            # Same-task cross-episode candidates need dynamics; cross-task ones can be
            # separated by task/scene identity alone.
            same_task_mask = torch.zeros_like(cross_mask)
            for i, row in enumerate(cross_indices):
                for k, j in enumerate(row):
                    if anchor_task_names[j] == anchor_task_names[i]:
                        same_task_mask[i, 1 + int(same[i]) + k] = True
            cross_task_mask = cross_mask & ~same_task_mask
            max_same_task = torch.where(same_task_mask, scores, missing).max(1).values
            max_cross_task = torch.where(cross_task_mask, scores, missing).max(1).values
            diagnostics.update({
                "same_task_cross_fraction": (same_task_mask.sum() / cross_mask.sum().clamp_min(1)).item(),
                "same_task_cross_acc": mean((positive > max_same_task).float(), same_task_mask.any(1)),
                "cross_task_cross_acc": mean((positive > max_cross_task).float(), cross_task_mask.any(1)),
                "same_task_cross_probability_per_candidate": per_candidate(same_task_mask),
                "cross_task_cross_probability_per_candidate": per_candidate(cross_task_mask),
            })
        for label, mask in (("executed", executed), ("tail", ~executed)):
            diagnostics[f"loss_worldlens_{label}"] = mean(losses, mask)
            diagnostics[f"candidate_acc_{label}"] = mean(accuracy, mask)
        return diagnostics


def calc_flow_matching_loss(
    model,
    x1,
    dino_features_list,
    qpos_history,
    task_cond=None,
    time_sampler="uniform",
    time_mu=0.0,
    time_sigma=1.0,
    use_velocity_weighting=False,
    alpha=0.2,
    sigma=0.01,
    # Future Feature Prediction
    future_feat_target=None,
    use_future_feat=False,
    lambda_future_feat=0.5,
    # WorldLens
    use_worldlens=False,
    lambda_worldlens=0.0,
    worldlens_temperature=0.07,
    world_feature_paths=None,
    same_episode_negative_features=None,
    worldlens_batch_indices=None,
    worldlens_interval_starts=None,
    worldlens_interval_scales=None,
    worldlens_episode_uids=None,
    worldlens_absolute_starts=None,
    worldlens_same_episode_distance_ratios=None,
    action_execution_horizon=16,
    task_names=None,
):
    """
    Flow Matching Loss (with optional Task Condition, Future-Feature Prediction and WorldLens)
    """
    device = x1.device
    bs = x1.shape[0]

    # 1. Sample noise x0
    x0 = torch.randn_like(x1)

    # 2. Sample timestep t
    if time_sampler == "uniform":
        t = torch.rand(bs, device=device)
    elif time_sampler == "logit_normal":
        normal_samples = torch.randn(bs, device=device)
        normal_samples = normal_samples * time_sigma + time_mu
        t = torch.sigmoid(normal_samples)
    else:
        raise ValueError(f"Unsupported time_sampler: {time_sampler}")

    # 3. Interpolate
    t_expand = t.view(bs, 1, 1)
    x_t = (1 - t_expand) * x0 + t_expand * x1

    # 4. Target vector field
    target_v = x1 - x0

    # 5. Forward
    preds = model(t,
                  noisy_actions=x_t,
                  dino_features_list=dino_features_list,
                  task_cond=task_cond,
                  qpos_history=qpos_history)

    pred_v_final = preds["final_pred"]
    cond_tokens = preds["cond_tokens"]

    # ==================== Velocity Weighting (sample-level) ====================
    if use_velocity_weighting:
        velocities = torch.diff(x1[:, :, :-1], dim=1)
        mean_vel = torch.mean(torch.abs(velocities), dim=(1, 2))
        weights = alpha + (1.0 - alpha) * torch.exp(-(mean_vel ** 2) / (2 * sigma ** 2))
    else:
        weights = torch.ones(bs, device=device)
        mean_vel = torch.zeros(bs, device=device)

    # ==================== Final Loss ====================
    loss_final_unreduced = F.mse_loss(pred_v_final, target_v, reduction='none')
    loss_final_per_sample = torch.mean(loss_final_unreduced, dim=(1, 2))
    loss_mse = torch.mean(loss_final_per_sample * weights)

    # These are reductions over an already materialized MSE tensor and add no
    # model forward/backward work. They expose degradation inside the action
    # chunk, especially the tokens that are actually executed by the policy.
    per_token_flow = loss_final_unreduced.mean(dim=-1)

    def weighted_token_range_loss(start, end):
        end = min(end, per_token_flow.shape[1])
        if start >= end:
            return float("nan")
        value = (per_token_flow[:, start:end] * weights[:, None]).mean()
        return value.detach().float().item()

    flow_position_diagnostics = {
        "loss_flow_pos_0_7": weighted_token_range_loss(0, 8),
        "loss_flow_pos_8_15": weighted_token_range_loss(8, 16),
        "loss_flow_pos_16_31": weighted_token_range_loss(16, 32),
        "loss_flow_executed": weighted_token_range_loss(
            0, int(action_execution_horizon)),
    }

    with torch.no_grad():
        final_hidden = preds["action_hidden"].float()
        hidden_diagnostics = {
            "final_hidden_norm": final_hidden.norm(dim=-1).mean().item(),
            "final_hidden_std": final_hidden.std(unbiased=False).item(),
        }

    # ==================== Future Feature Prediction Loss ====================
    loss_future_feat = torch.tensor(0.0, device=device)

    if use_future_feat and future_feat_target is not None:
        # Gradients flow back into the adapter / DiT (auxiliary supervision that
        # shapes the representation); the target comes from the frozen DINO and
        # naturally carries no gradient
        pred_future = model.future_feat_decoder(cond_tokens)        # (B, M, D_dino)
        loss_future_feat = future_feature_cosine_loss(pred_future, future_feat_target)

    # ==================== WorldLens Loss ====================
    loss_worldlens = torch.tensor(0.0, device=device)
    worldlens_diagnostics = {
        "pos_sim": 0.0,
        "negative_sim": 0.0,
        "retrieval_acc": 0.0,
        "candidate_acc": float("nan"),
        "worldlens_sample_count": 0,
    }
    if use_worldlens and world_feature_paths:
        loss_worldlens, worldlens_diagnostics = model.compute_worldlens_loss(
            action_hidden=preds["action_hidden"],
            world_feature_paths=world_feature_paths,
            same_episode_negative_features=same_episode_negative_features,
            batch_indices=worldlens_batch_indices,
            interval_starts=worldlens_interval_starts,
            interval_scales=worldlens_interval_scales,
            episode_uids=worldlens_episode_uids,
            absolute_starts=worldlens_absolute_starts,
            temperature=worldlens_temperature,
            action_execution_horizon=action_execution_horizon,
            task_names=task_names,
            same_episode_distance_ratios=worldlens_same_episode_distance_ratios,
        )

    # ==================== Total Loss ====================
    loss_base = loss_mse + lambda_future_feat * loss_future_feat
    weighted_worldlens = lambda_worldlens * loss_worldlens
    loss = loss_base + weighted_worldlens
    worldlens_base_ratio = (
        weighted_worldlens.detach().float() / loss_base.detach().float().clamp_min(1e-12))

    return loss, {
        "pred_v": pred_v_final,
        "target_v": target_v,
        "mean_chunk_vel": mean_vel.mean().item(),
        "mean_loss_weight": weights.mean().item(),
        "loss_mse": loss_mse.item() if isinstance(loss_mse, torch.Tensor) else loss_mse,
        "loss_future_feat": loss_future_feat.item() if isinstance(loss_future_feat, torch.Tensor) else loss_future_feat,
        "loss_worldlens": loss_worldlens.item() if isinstance(loss_worldlens, torch.Tensor) else loss_worldlens,
        "lambda_worldlens": float(lambda_worldlens),
        "loss_base": loss_base.detach().item(),
        "weighted_worldlens": weighted_worldlens.detach().item(),
        "worldlens_base_ratio": worldlens_base_ratio.item(),
        **flow_position_diagnostics,
        **hidden_diagnostics,
        "_loss_base_tensor": loss_base,
        "_loss_worldlens_tensor": loss_worldlens,
        **worldlens_diagnostics,
    }
