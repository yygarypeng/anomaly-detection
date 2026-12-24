import torch
import torch.nn as nn
import torch.nn.functional as F

# Teacher Model:
# Input:
#     - part_x:    (B, 256, 10) float32
#                     [log1p_PT, Eta, sin_Phi, cos_Phi, log1p_Mass, Charge,
#                     signed_log1p_D0, signed_log1p_DZ, log1p_ErrorD0, log1p_ErrorDZ]
#     - part_pid:  (B, 256)     long (0=padding, 1=neutral Hadron, 2=charged Hadron, 3=photon, 4=electron, 5=muon)
#     - part_mask: (B, 256)     bool (True=valid particle, False=padding)
#     - met_x:     (B, 3)       float32
#                     [log1p_MET, sin_Phi, cos_Phi]
# Output:
#     - logits: (B, 42) 42 Seen SM Process classification
#     - z_t:    (B, 32) 32 physical latent space (For Student model to learn)
#     - hidden_states (chosen): Transformer [CLS] representation

class FullRecoTeacherModel(nn.Module):

    def __init__(
        self,
        num_part_cont: int = 10,
        num_pid_classes: int = 6,   # 0: padding
        pid_emb_dim: int = 16,
        num_met_feats: int = 3,     # log1p_MET, sin_Phi, cos_Phi
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        latent_dim: int = 32,
        num_classes: int = 42,
    ):
        super().__init__()
        self.d_model = d_model
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        # 1. Particle Tokenization
        self.pid_embedding = nn.Embedding(
            num_embeddings=num_pid_classes,
            embedding_dim=pid_emb_dim,
            padding_idx=0,
        )
        self.part_proj = nn.Sequential(
            nn.Linear(num_part_cont + pid_emb_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 2. MET Tokenization
        self.met_proj = nn.Sequential(
            nn.Linear(num_met_feats, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # 3. Special Tokens & Token-Type Embeddings
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.part_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.met_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # 4. Pre-LN Transformer Encoder
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)

        # 5. Penultimate Latent Bottleneck (dimension = latent_dim)
        self.latent_proj = nn.Linear(d_model, latent_dim)

        # 6. 42-Class Process Classification Head
        self.classifier = nn.Linear(latent_dim, num_classes)

    def forward(
        self,
        part_x: torch.Tensor,
        part_pid: torch.Tensor,
        part_mask: torch.Tensor,
        met_x: torch.Tensor,
        return_hidden: bool = False,
    ):
        B = part_x.size(0)
        device = part_x.device

        # --- Tokenize Particles ---
        pid_emb = self.pid_embedding(part_pid)                    # (B, 256, pid_emb_dim)
        part_in = torch.cat([part_x, pid_emb], dim=-1)            # (B, 256, 10 + pid_emb_dim)
        part_tok = self.part_proj(part_in) + self.part_type_emb   # (B, 256, d_model)
        # make sure the paddings are always 0
        part_tok = part_tok * part_mask.unsqueeze(-1).to(part_tok.dtype)

        # --- Tokenize MET ---
        met_tok = self.met_proj(met_x).unsqueeze(1) + self.met_type_emb  # (B, 1, d_model)

        # --- Prepend [CLS] Token ---
        cls_tok = self.cls_token.expand(B, 1, -1)                 # (B, 1, d_model)
        seq = torch.cat([cls_tok, part_tok, met_tok], dim=1)      # (B, 258, d_model)

        # --- Build Padding Mask ---
        valid_flag = torch.zeros((B, 1), dtype=torch.bool, device=device)
        key_padding_mask = torch.cat([valid_flag, ~part_mask, valid_flag], dim=1)  # (B, 258)

        # --- Transformer Encoder ---
        hidden_cls = []
        x = seq
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=key_padding_mask)
            if return_hidden:
                hidden_cls.append(x[:, 0, :])

        # --- Latent Space (32D) & Classifier (42 Classes) ---
        cls_out = self.final_norm(x[:, 0, :])                     # (B, d_model)
        z_t = self.latent_proj(cls_out)                           # (B, 32)
        logits = self.classifier(z_t)                             # (B, 42)

        if return_hidden:
            return logits, z_t, hidden_cls
        return logits, z_t

### Loss ###
# Cross-Entropy + Variance-Covariance Regularization (VCReg)
# - 預設對 32 維 latent space z_t 施加 Variance 與 Covariance 正則化
# - 若傳入 hidden_states 且 apply_on_hidden=True，則比照 arXiv:2610.13437
#   同時對 Transformer 中間隱藏層施加 VCReg

class CEVCRegLoss(nn.Module):

    def __init__(
        self,
        alpha_var: float = 1.0,
        beta_cov: float = 0.1,
        gamma: float = 1.0,
        eps: float = 1e-4,
        label_smoothing: float = 0.0,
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
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def _vcreg_terms(self, z: torch.Tensor):
        N, D = z.shape
        # 1. Variance term: 強制每個維度在 batch 內的標準差 >= gamma (防止維度塌縮)
        std = torch.sqrt(z.var(dim=0, unbiased=True) + self.eps)
        var_loss = F.relu(self.gamma - std).mean()

        # 2. Covariance term: 懲罰非對角線元素 (防止維度高度相關)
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

        if self.apply_on_hidden and hidden_states is not None:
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