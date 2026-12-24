import torch
import torch.nn as nn
import torch.nn.functional as F


# define max_pool mask, if particle is padded, return 0.0

def masked_max_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # x: (B, L, D), mask: (B, L) with True = real particle
    has_any = mask.any(dim=1, keepdim=True)  # (B, 1)
    neg_val = torch.tensor(-1e9, dtype=x.dtype, device=x.device)
    x_masked = torch.where(mask.unsqueeze(-1), x, neg_val)
    max_val = x_masked.max(dim=1).values     # (B, D)
    return torch.where(has_any, max_val, torch.zeros_like(max_val))


# define mean_pool mask, if particle is padded, return 0.0

def masked_mean_pool(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # x: (B, L, D), mask: (B, L) with True = real particle
    mask_f = mask.unsqueeze(-1).to(x.dtype)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    return (x * mask_f).sum(dim=1) / denom


# define paticle (and PID) pairwise bias matrix, return bias matrix (B, nhead, L, L), where L = N + 1, L = particle number

class PairwiseInteractionEncoder(nn.Module):

    def __init__(self, nhead: int = 8, pair_hidden: int = 32, num_token_types: int = 7):
        super().__init__()
        self.num_token_types = num_token_types  # 0=pad, 1~5=particles, 6=MET
        self.num_pair_types = num_token_types * num_token_types  # 7 * 7 = 49

        # 8 continuous pairwise features -> pair_hidden
        self.cont_proj = nn.Linear(8, pair_hidden)
        # Learnable embedding for each (type_i, type_j) pair
        self.pid_pair_emb = nn.Embedding(self.num_pair_types, pair_hidden)

        # Tiny pointwise MLP to produce one bias per attention head
        self.norm = nn.LayerNorm(pair_hidden)
        self.out_proj = nn.Linear(pair_hidden, nhead)

    @torch.no_grad()
    def _build_pair_features(
        self,
        part_raw: torch.Tensor,
        part_pid: torch.Tensor,
        part_mask: torch.Tensor,
        met_raw: torch.Tensor,
    ):
        
        # Compute physics pair features in float32 using raw (un-standardized) HDF5 values.
        # part_raw order:
        #     0: log1p_PT, 1: Eta, 2: sin_Phi, 3: cos_Phi, 4: log1p_Mass, 5: Charge, ...
        # met_raw order:
        #     0: log1p_MET, 1: sin_Phi, 2: cos_Phi
        
        B, N, _ = part_raw.shape
        device = part_raw.device
        L = N + 1  # 128 particles + 1 MET token = 129

        # Always compute kinematics in float32 so expm1 / sinh / log stay safe
        p_raw = part_raw.float()
        m_raw = met_raw.float()
        mask_f = part_mask.float()

        # Recover real physical units (clamp extremes to avoid overflow)
        pt = torch.expm1(p_raw[..., 0].clamp(min=0.0, max=12.0)) * mask_f
        eta = p_raw[..., 1].clamp(min=-6.0, max=6.0) * mask_f
        sin_phi = p_raw[..., 2] * mask_f
        cos_phi = p_raw[..., 3] * mask_f
        mass = torch.expm1(p_raw[..., 4].clamp(min=0.0, max=10.0)) * mask_f
        charge = p_raw[..., 5] * mask_f

        # --- 1. Particle-Particle features (B, N, N) ---
        deta = eta.unsqueeze(2) - eta.unsqueeze(1)
        sin_dphi = sin_phi.unsqueeze(2) * cos_phi.unsqueeze(1) - cos_phi.unsqueeze(2) * sin_phi.unsqueeze(1)
        cos_dphi = cos_phi.unsqueeze(2) * cos_phi.unsqueeze(1) + sin_phi.unsqueeze(2) * sin_phi.unsqueeze(1)
        dphi = torch.atan2(sin_dphi, cos_dphi)

        dR = torch.sqrt(deta * deta + dphi * dphi + 1e-8)
        pt_i = pt.unsqueeze(2)
        pt_j = pt.unsqueeze(1)
        pt_min = torch.minimum(pt_i, pt_j)

        log_dR = torch.log(dR + 1e-4)
        log_kT = torch.log(pt_min * dR + 1e-4)
        log_z = torch.log(pt_min / (pt_i + pt_j + 1e-4) + 1e-4)

        # Pair invariant mass squared: m_ij^2 = m_i^2 + m_j^2 + 2*(E_i*E_j - p_i . p_j)
        px = pt * cos_phi
        py = pt * sin_phi
        pz = pt * torch.sinh(eta)
        p_vec = torch.stack([px, py, pz], dim=-1)  # (B, N, 3)
        E = torch.sqrt((p_vec * p_vec).sum(dim=-1) + mass * mass + 1e-8)

        p_dot = torch.bmm(p_vec, p_vec.transpose(1, 2))  # (B, N, N)
        m2_single = mass * mass
        m2 = m2_single.unsqueeze(2) + m2_single.unsqueeze(1) + 2.0 * (E.unsqueeze(2) * E.unsqueeze(1) - p_dot)
        log_m2 = torch.log(m2.clamp(min=1e-4))

        # Charge product: -1 = opposite sign, +1 = same sign, 0 = neutral involved
        q_prod = charge.unsqueeze(2) * charge.unsqueeze(1)

        # Valid mask for off-diagonal real particle pairs
        diag = torch.eye(N, dtype=torch.bool, device=device).unsqueeze(0)
        pp_valid = (part_mask.unsqueeze(2) & part_mask.unsqueeze(1) & (~diag)).float()

        # --- 2. Particle-MET features (B, N) ---
        met = torch.expm1(m_raw[:, 0].clamp(min=0.0, max=12.0))
        met_sin = m_raw[:, 1]
        met_cos = m_raw[:, 2]

        cos_dphi_m = cos_phi * met_cos.unsqueeze(1) + sin_phi * met_sin.unsqueeze(1)
        sin_dphi_m = sin_phi * met_cos.unsqueeze(1) - cos_phi * met_sin.unsqueeze(1)
        abs_dphi_m = torch.abs(torch.atan2(sin_dphi_m, cos_dphi_m)) * mask_f

        # Transverse mass mT between each particle and MET
        mT_sq = (2.0 * pt * met.unsqueeze(1) * (1.0 - cos_dphi_m).clamp(min=0.0)).clamp(min=0.0)
        log_mT = torch.log(torch.sqrt(mT_sq + 1e-8) + 1e-4) * mask_f

        # --- 3. Pack everything into one (B, L, L, 8) tensor ---
        pair_cont = torch.zeros((B, L, L, 8), dtype=torch.float32, device=device)
        pair_cont[:, :N, :N, 0] = log_dR * pp_valid
        pair_cont[:, :N, :N, 1] = log_kT * pp_valid
        pair_cont[:, :N, :N, 2] = log_z * pp_valid
        pair_cont[:, :N, :N, 3] = log_m2 * pp_valid
        pair_cont[:, :N, :N, 4] = q_prod * pp_valid

        # Fill Particle-MET row and column symmetrically
        pair_cont[:, :N, N, 5] = abs_dphi_m
        pair_cont[:, N, :N, 5] = abs_dphi_m
        pair_cont[:, :N, N, 6] = log_mT
        pair_cont[:, N, :N, 6] = log_mT
        pair_cont[:, :N, N, 7] = mask_f  # flag showing this edge involves MET
        pair_cont[:, N, :N, 7] = mask_f

        # --- 4. Discrete PID pair index (0..48) ---
        met_pid = torch.full((B, 1), 6, dtype=torch.long, device=device)
        seq_pid = torch.cat([part_pid, met_pid], dim=1)  # (B, L)
        pair_id = seq_pid.unsqueeze(2) * self.num_token_types + seq_pid.unsqueeze(1)  # (B, L, L)

        return pair_cont, pair_id

    def forward(
        self,
        part_raw: torch.Tensor,
        part_pid: torch.Tensor,
        part_mask: torch.Tensor,
        met_raw: torch.Tensor,
    ) -> torch.Tensor:
        pair_cont, pair_id = self._build_pair_features(part_raw, part_pid, part_mask, met_raw)
        # Cast to match model dtype under autocast (e.g. bfloat16)
        h = self.cont_proj(pair_cont.to(self.cont_proj.weight.dtype)) + self.pid_pair_emb(pair_id)
        h = F.gelu(self.norm(h))
        bias = self.out_proj(h)  # (B, L, L, nhead)
        return bias.permute(0, 3, 1, 2).contiguous()  # (B, nhead, L, L)


# Pre-LN Transformer for particles and MET.
# Add ParT-like pairwise bias directly inside native PyTorch SDPA (no Triton needed).

class ParticleAttentionBlock(nn.Module):

    def __init__(self, d_model: int = 256, nhead: int = 8, dim_feedforward: int = 512, dropout: float = 0.05):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.attn_dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_bias: torch.Tensor,
        seq_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        # x: (B, L, D), attn_bias: (B, nhead, L, L), seq_valid_mask: (B, L) True = valid
        B, L, D = x.shape
        h = self.norm1(x)

        qkv = self.qkv_proj(h).view(B, L, 3, self.nhead, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each is (B, L, nhead, head_dim)
        q = q.transpose(1, 2)        # (B, nhead, L, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Native SDPA: adds float attn_bias to QK^T / sqrt(d) before softmax
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias.to(q.dtype),
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.resid_drop1(self.out_proj(attn_out))
        x = x + self.ffn(self.norm2(x))

        # Keep padded token slots strictly zero
        x = x * seq_valid_mask.unsqueeze(-1).to(x.dtype)
        return x


# Pre-LN Class Attention block
# Only [CLS] acts as Query
# [CLS] + encoded particles + MET act as Keys and Values.

class ClassAttentionBlock(nn.Module):

    def __init__(self, d_model: int = 256, nhead: int = 8, dim_feedforward: int = 512, dropout: float = 0.05):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.attn_dropout = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        cls_tok: torch.Tensor,
        seq_x: torch.Tensor,
        cls_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        # cls_tok: (B, 1, D), seq_x: (B, L, D)
        # cls_valid_mask: (B, 1, 1, L+1) bool with True = keep, False = hide (SDPA rule!)
        B, _, D = cls_tok.shape
        full_in = torch.cat([cls_tok, seq_x], dim=1)  # (B, L+1, D)
        L_full = full_in.size(1)

        q = self.q_proj(self.norm1(cls_tok)).view(B, 1, self.nhead, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(self.norm1(full_in)).view(B, L_full, 2, self.nhead, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=cls_valid_mask,
            dropout_p=self.attn_dropout if self.training else 0.0,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, 1, D)
        cls_tok = cls_tok + self.resid_drop1(self.out_proj(attn_out))
        cls_tok = cls_tok + self.ffn(self.norm2(cls_tok))
        return cls_tok


# Stage 1 Offline Teacher Model (v3 - ParT-style):
#   - Uses top `max_particles` (default 128) particles sorted by pT (auto-slices if 256 are passed)
#   - Strengthens PID with input gating + FiLM modulation
#   - Adds ParT-style pairwise physics & PID-pair attention bias
#   - Uses 6 Particle Attention blocks + 2 Class Attention blocks
#   - Hybrid readout: [CLS] + global MaskedMax + Type-Aware Pooling (Lepton / Photon / Hadron) + MET
#   - Outputs 32D latent space z_t (for VCReg & Student distillation) and 42-class logits

class FullRecoTeacherModelV3(nn.Module):

    def __init__(
        self,
        max_particles: int = 128,   # keep top 128 highest-pT particles
        num_part_cont: int = 10,
        num_pid_classes: int = 6,   # 0: padding, 1: neu_had, 2: ch_had, 3: photon, 4: ele, 5: muon
        pid_emb_dim: int = 32,
        num_met_feats: int = 3,     # log1p_MET, sin_Phi, cos_Phi (no MET_Eta)
        d_model: int = 256,
        nhead: int = 8,
        num_part_layers: int = 6,
        num_cls_layers: int = 2,
        dim_feedforward: int = 512,
        pair_hidden: int = 32,
        group_dim: int = 128,
        dropout: float = 0.05,
        latent_dim: int = 32,
        num_classes: int = 42,
    ):
        super().__init__()
        self.max_particles = max_particles
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        # Built-in Z-score stats (default: mean=0, std=1; call set_norm_stats before training)
        self.register_buffer("part_mean", torch.zeros(1, 1, num_part_cont))
        self.register_buffer("part_std", torch.ones(1, 1, num_part_cont))
        self.register_buffer("met_mean", torch.zeros(1, num_met_feats))
        self.register_buffer("met_std", torch.ones(1, num_met_feats))

        # 1. PID-conditioned Particle Tokenizer (input gate + FiLM)
        self.pid_embedding = nn.Embedding(num_pid_classes, pid_emb_dim, padding_idx=0)
        # Let each PID scale/shift the 10 raw features differently (starts at identity: 1 + 0)
        self.pid_in_scale = nn.Embedding(num_pid_classes, num_part_cont, padding_idx=0)
        self.pid_in_shift = nn.Embedding(num_pid_classes, num_part_cont, padding_idx=0)
        nn.init.zeros_(self.pid_in_scale.weight)
        nn.init.zeros_(self.pid_in_shift.weight)

        self.part_fc1 = nn.Linear(num_part_cont + pid_emb_dim, d_model)
        # FiLM layer: uses PID to modulate hidden features (scale & shift)
        self.pid_film = nn.Linear(pid_emb_dim, 2 * d_model)
        nn.init.zeros_(self.pid_film.weight)
        nn.init.zeros_(self.pid_film.bias)
        self.part_fc2 = nn.Linear(d_model, d_model)

        # 2. MET Tokenizer (separate MLP)
        self.met_proj = nn.Sequential(
            nn.Linear(num_met_feats, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Token-type tags so the model always knows particle vs. MET
        self.part_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.met_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # 3. ParT Pairwise Attention Bias Encoder
        self.pair_encoder = PairwiseInteractionEncoder(
            nhead=nhead,
            pair_hidden=pair_hidden,
            num_token_types=num_pid_classes + 1,  # 0..5 particles + 6 MET
        )

        # 4. Stage A: Particle Attention Blocks
        self.part_layers = nn.ModuleList([
            ParticleAttentionBlock(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(num_part_layers)
        ])
        self.seq_norm = nn.LayerNorm(d_model)

        # 5. Stage B: Class Attention Blocks
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cls_layers = nn.ModuleList([
            ClassAttentionBlock(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
            )
            for _ in range(num_cls_layers)
        ])
        self.cls_norm = nn.LayerNorm(d_model)

        # 6. Hybrid Readout (Global Max + Type-Aware Pooling + MET)
        self.group_proj = nn.Linear(d_model, group_dim)
        # Concat size: cls (d_model) + global_max (d_model) + [lep_max, gam_max, had_mean, met_out] (4 * group_dim)
        readout_dim = 2 * d_model + 4 * group_dim
        self.readout_mlp = nn.Sequential(
            nn.Linear(readout_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # 7. Penultimate 32D Latent Space (NO ReLU so positive & negative values stay symmetric)
        self.latent_proj = nn.Linear(d_model, latent_dim)

        # 8. 42-Class Seen SM Process Classifier
        self.classifier = nn.Linear(latent_dim, num_classes)

    def set_norm_stats(self, part_mean, part_std, met_mean, met_std):
        """Load train_stats into model buffers so they are saved with the checkpoint."""
        device = self.part_mean.device
        self.part_mean.copy_(torch.as_tensor(part_mean, dtype=torch.float32, device=device).view(1, 1, -1))
        self.part_std.copy_(torch.as_tensor(part_std, dtype=torch.float32, device=device).clamp(min=1e-6).view(1, 1, -1))
        self.met_mean.copy_(torch.as_tensor(met_mean, dtype=torch.float32, device=device).view(1, -1))
        self.met_std.copy_(torch.as_tensor(met_std, dtype=torch.float32, device=device).clamp(min=1e-6).view(1, -1))

    def forward(
        self,
        part_raw: torch.Tensor,
        part_pid: torch.Tensor,
        part_mask: torch.Tensor,
        met_raw: torch.Tensor,
        return_hidden: bool = False,
    ):
        """
        Input:
            - part_raw:  (B, 128, 10) float32, raw HDF5 values (BEFORE Z-score! If 256 given, auto-slices to 128)
            - part_pid:  (B, 128)     long,    0=pad, 1=neu_had, 2=ch_had, 3=photon, 4=ele, 5=muon
            - part_mask: (B, 128)     bool,    True=valid particle, False=padding
            - met_raw:   (B, 3)       float32, raw HDF5 values [log1p_MET, sin_Phi, cos_Phi]
        Output:
            - logits: (B, 42)
            - z_t:    (B, 32)
            - hidden_states (optional): list of layer summaries if return_hidden=True
        """
        # Safety check: if caller passes 256 particles, automatically keep only the top max_particles
        if self.max_particles is not None and part_raw.size(1) > self.max_particles:
            part_raw = part_raw[:, :self.max_particles]
            part_pid = part_pid[:, :self.max_particles]
            part_mask = part_mask[:, :self.max_particles]

        B, N, _ = part_raw.shape
        device = part_raw.device

        # --- Step 1: Build ParT pairwise attention bias from raw physical kinematics ---
        attn_bias = self.pair_encoder(part_raw, part_pid, part_mask, met_raw)  # (B, nhead, N+1, N+1)

        # Build sequence validity mask (128 particles + 1 MET; MET is always valid)
        met_valid = torch.ones((B, 1), dtype=torch.bool, device=device)
        seq_valid_mask = torch.cat([part_mask, met_valid], dim=1)  # (B, N+1) True = valid

        # Hide padded keys by putting a huge negative bias (-1e9 is safe in both bf16 and fp32)
        key_pad_mask = (~seq_valid_mask).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N+1)
        attn_bias = attn_bias.masked_fill(key_pad_mask, -1e9)

        # --- Step 2: Standardize continuous inputs & zero out padding ---
        part_x = (part_raw - self.part_mean.to(part_raw.dtype)) / self.part_std.to(part_raw.dtype)
        part_x = part_x * part_mask.unsqueeze(-1).to(part_x.dtype)
        met_x = (met_raw - self.met_mean.to(met_raw.dtype)) / self.met_std.to(met_raw.dtype)

        # --- Step 3: PID-conditioned Particle Tokenization ---
        pid_emb = self.pid_embedding(part_pid)  # (B, N, pid_emb_dim)
        in_scale = 1.0 + self.pid_in_scale(part_pid)
        in_shift = self.pid_in_shift(part_pid)
        part_x_mod = in_scale * part_x + in_shift

        h = self.part_fc1(torch.cat([part_x_mod, pid_emb], dim=-1))
        d_gamma, beta = self.pid_film(pid_emb).chunk(2, dim=-1)
        h = F.gelu((1.0 + d_gamma) * h + beta)
        part_tok = self.part_fc2(h) + self.part_type_emb
        part_tok = part_tok * part_mask.unsqueeze(-1).to(part_tok.dtype)

        # --- Step 4: MET Tokenization & Sequence Assembly ---
        met_tok = self.met_proj(met_x).unsqueeze(1) + self.met_type_emb  # (B, 1, D)
        x = torch.cat([part_tok, met_tok], dim=1)                        # (B, N+1, D)

        # --- Step 5: Stage A - Particle Attention Blocks ---
        hidden_states = []
        for layer in self.part_layers:
            x = layer(x, attn_bias=attn_bias, seq_valid_mask=seq_valid_mask)
            if return_hidden:
                hidden_states.append(masked_mean_pool(x, seq_valid_mask))

        x = self.seq_norm(x)

        # --- Step 6: Stage B - Class Attention Blocks ---
        cls_tok = self.cls_token.expand(B, 1, -1)
        cls_valid_flag = torch.ones((B, 1), dtype=torch.bool, device=device)
        # SDPA bool mask: True = keep, False = mask out
        cls_valid_mask = torch.cat([cls_valid_flag, seq_valid_mask], dim=1).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N+2)

        for cls_layer in self.cls_layers:
            cls_tok = cls_layer(cls_tok, x, cls_valid_mask=cls_valid_mask)
            if return_hidden:
                hidden_states.append(cls_tok.squeeze(1))

        cls_out = self.cls_norm(cls_tok.squeeze(1))  # (B, D)

        # --- Step 7: Hybrid Readout (preserves max |D0|, rare leptons/photons, L1T-safe hadrons) ---
        part_out = x[:, :N, :]  # (B, N, D)
        met_out = x[:, N, :]    # (B, D)

        # Global max across all valid particles (catches single high-pT or large-D0 particle)
        global_max = masked_max_pool(part_out, part_mask)  # (B, D)

        # Type-aware pooled features (merge neutral & charged hadrons so we don't overfit L1 track loss)
        g_part = self.group_proj(part_out)  # (B, N, group_dim)
        g_met = self.group_proj(met_out)    # (B, group_dim)

        lep_mask = part_mask & ((part_pid == 4) | (part_pid == 5))  # electrons + muons
        gam_mask = part_mask & (part_pid == 3)                      # photons
        had_mask = part_mask & ((part_pid == 1) | (part_pid == 2))  # neutral + charged hadrons

        lep_max = masked_max_pool(g_part, lep_mask)
        gam_max = masked_max_pool(g_part, gam_mask)
        had_mean = masked_mean_pool(g_part, had_mask)

        fused = torch.cat([cls_out, global_max, lep_max, gam_max, had_mean, g_met], dim=-1)
        event_repr = self.readout_mlp(fused)

        # --- Step 8: 32D Latent Space & 42-Class Classifier ---
        z_t = self.latent_proj(event_repr)  # (B, 32)
        logits = self.classifier(z_t)       # (B, 42)

        if return_hidden:
            return logits, z_t, hidden_states
        return logits, z_t


# Loss same as v1
# Cross-Entropy + Variance-Covariance Regularization (VCReg).
# Keeps all 32 latent dimensions spread out (std >= gamma) and uncorrelated.

class CEVCRegLoss(nn.Module):

    def __init__(
        self,
        alpha_var: float = 1.0,
        beta_cov: float = 0.1,
        gamma: float = 1.0,
        eps: float = 1e-4,
        label_smoothing: float = 0.0,
        class_weights: torch.Tensor | None = None,
        apply_on_hidden: bool = False,
        hidden_weight: float = 0.2,
    ):
        super().__init__()
        self.alpha_var = alpha_var
        self.beta_cov = beta_cov
        self.gamma = gamma
        self.eps = eps
        self.apply_on_hidden = apply_on_hidden
        self.hidden_weight = hidden_weight
        self.ce = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)

    def _vcreg_terms(self, z: torch.Tensor):
        N, D = z.shape
        # Variance loss: push each dim's std to be at least gamma (stops dead dims)
        std = torch.sqrt(z.var(dim=0, unbiased=True) + self.eps)
        var_loss = F.relu(self.gamma - std).mean()

        # Covariance loss: push off-diagonal entries toward 0 (keeps dims independent)
        z_centered = z - z.mean(dim=0, keepdim=True)
        cov = (z_centered.T @ z_centered) / (N - 1)
        off_diag_mask = ~torch.eye(D, dtype=torch.bool, device=z.device)
        cov_loss = cov[off_diag_mask].pow(2).sum() / D

        return var_loss, cov_loss

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        z_t: torch.Tensor,
        hidden_states: list[torch.Tensor] | None = None,
    ):
        ce_loss = self.ce(logits, targets)
        var_loss, cov_loss = self._vcreg_terms(z_t)
        total_loss = ce_loss + self.alpha_var * var_loss + self.beta_cov * cov_loss

        if self.apply_on_hidden and hidden_states is not None and len(hidden_states) > 0:
            h_var_total = 0.0
            h_cov_total = 0.0
            for h in hidden_states:
                hv, hc = self._vcreg_terms(h)
                h_var_total = h_var_total + hv
                h_cov_total = h_cov_total + hc
            n_h = len(hidden_states)
            total_loss = total_loss + self.hidden_weight * (
                self.alpha_var * (h_var_total / n_h) + self.beta_cov * (h_cov_total / n_h)
            )

        metrics = {
            "loss": total_loss.item(),
            "ce": ce_loss.item(),
            "var": var_loss.item(),
            "cov": cov_loss.item(),
        }
        return total_loss, metrics