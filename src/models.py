"""
Deep Learning Architectures for Cross-Dialect Speech Anti-Spoofing:
1. `LCNN`: Light Convolutional Neural Network with Max-Feature-Map activation on log-Mel features.
2. `AASIST`: End-to-End Spectro-Temporal Graph Attention Network on raw waveforms.
3. `XLSRLinear`: Top-layer (Layer 24) frozen Wav2Vec 2.0 XLS-R pooling + Linear classifier.
4. `XLSRSLS`: Paper-faithful Sensitive Layer Selection classifier over frozen Wav2Vec 2.0 XLS-R
   (Zhang et al., ACM MM 2024).
5. `XLSRHACA` (Proposed): Hierarchical Layer Attention + Temporal-Variance Bottleneck Adapter +
   Batch-Normalized Projection + One-Class Prototype Angular Margin Learning.
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaxFeatureMap2D(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.size(1) // 2
        return torch.max(x[:, :c], x[:, c:])


class LCNN(nn.Module):
    """Light Convolutional Neural Network baseline on 2D log-Mel spectrograms [B, 64, T]."""
    def __init__(self, emb_dim: int = 128):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2)
        self.mfm1 = MaxFeatureMap2D()
        self.pool1 = nn.MaxPool2d(2, 2)

        self.conv2 = nn.Conv2d(16, 48, kernel_size=3, padding=1)
        self.mfm2 = MaxFeatureMap2D()
        self.bn2 = nn.BatchNorm2d(24)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.conv3 = nn.Conv2d(24, 64, kernel_size=3, padding=1)
        self.mfm3 = MaxFeatureMap2D()
        self.bn3 = nn.BatchNorm2d(32)
        self.pool3 = nn.AdaptiveAvgPool2d((4, 4))

        self.fc_emb = nn.Linear(32 * 4 * 4, emb_dim)
        self.classifier = nn.Linear(emb_dim, 2)

    def forward(self, log_mel: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = log_mel.unsqueeze(1)
        x = self.pool1(self.mfm1(self.conv1(x)))
        x = self.pool2(self.bn2(self.mfm2(self.conv2(x))))
        x = self.pool3(self.bn3(self.mfm3(self.conv3(x))))
        emb = F.relu(self.fc_emb(x.flatten(1)))
        logits = self.classifier(emb)
        return logits, F.normalize(emb, p=2, dim=-1)


class GraphAttentionBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim, bias=False)
        self.att_vec = nn.Linear(out_dim * 2, 1, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor]:
        B, N, _ = h.shape
        p = self.proj(h)
        hi = p.unsqueeze(2).expand(B, N, N, -1)
        hj = p.unsqueeze(1).expand(B, N, N, -1)
        attn = F.softmax(F.leaky_relu(self.att_vec(torch.cat([hi, hj], dim=-1)).squeeze(-1), 0.2), dim=-1)
        return F.elu(self.norm(torch.bmm(attn, p)))


class AASIST(nn.Module):
    """End-to-End Spectro-Temporal Graph Attention Network baseline on raw waveforms [B, L]."""
    def __init__(self, emb_dim: int = 128):
        super().__init__()
        self.front_conv = nn.Conv1d(1, 32, kernel_size=129, stride=16, padding=64, bias=False)
        self.front_bn = nn.BatchNorm1d(32)
        self.enc = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=(2, 2), padding=1),
            nn.BatchNorm2d(16),
            nn.SELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=(2, 4), padding=1),
            nn.BatchNorm2d(32),
            nn.SELU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=(1, 4), padding=1),
            nn.BatchNorm2d(32),
            nn.SELU(),
            nn.AdaptiveAvgPool2d((8, 16)),
        )
        self.gal_s = GraphAttentionBlock(32, 32)
        self.gal_t = GraphAttentionBlock(32, 32)
        self.gal_st = GraphAttentionBlock(32, 32)
        self.fc_emb = nn.Linear(64, emb_dim)
        self.classifier = nn.Linear(emb_dim, 2)

    def forward(self, wav: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.selu(self.front_bn(self.front_conv(wav.unsqueeze(1))))
        fmap = self.enc(x.unsqueeze(1))
        h_s = fmap.amax(dim=3).transpose(1, 2)
        h_t = fmap.amax(dim=2).transpose(1, 2)
        g_s = self.gal_s(h_s)
        g_t = self.gal_t(h_t)
        g_st = self.gal_st(torch.cat([g_s, g_t], dim=1))
        feat = torch.cat([g_st.amax(dim=1), g_st.mean(dim=1)], dim=-1)
        emb = F.elu(self.fc_emb(feat))
        logits = self.classifier(emb)
        return logits, F.normalize(emb, p=2, dim=-1)


class XLSRLinear(nn.Module):
    """Top-layer (Layer 24) frozen Wav2Vec 2.0 XLS-R mean pooling + Linear classifier."""
    def __init__(self, hidden_dim: int = 1024, emb_dim: int = 128):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc_emb = nn.Linear(hidden_dim, emb_dim)
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(emb_dim, 2)

    def forward(self, mu_layers: torch.Tensor, sd_layers: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        top = self.norm(mu_layers[:, -1, :])
        emb = F.gelu(self.fc_emb(self.dropout(top)))
        logits = self.classifier(emb)
        return logits, F.normalize(emb, p=2, dim=-1)


class XLSRSLS(nn.Module):
    """Sensitive Layer Selection classifier over frozen Wav2Vec 2.0 XLS-R (Zhang et al., ACM MM 2024)."""
    def __init__(self, hidden_dim: int = 1024, emb_dim: int = 128):
        super().__init__()
        self.layer_gate = nn.Linear(hidden_dim, 1)
        self.fc1 = nn.Linear(hidden_dim, emb_dim)
        self.dropout = nn.Dropout(0.25)
        self.classifier = nn.Linear(emb_dim, 2)

    def forward(self, mu_layers: torch.Tensor, sd_layers: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        alpha = torch.sigmoid(self.layer_gate(mu_layers))
        alpha = alpha / (alpha.sum(dim=1, keepdim=True) + 1e-7)
        fm = (mu_layers * alpha).sum(dim=1)
        emb = F.silu(self.fc1(self.dropout(fm)))
        logits = self.classifier(emb)
        return logits, F.normalize(emb, p=2, dim=-1)


class XLSRHACA(nn.Module):
    """
    Proposed XLSR-HACA Model:
    1. Hierarchical Layer Attention with Acoustic-Phonetic Prior over 24 XLS-R layers.
    2. Batch-Normalized Feature Projection + Zero-Initialized Bottleneck Variance Adapter.
    3. Normalized Hyperspherical Embedding for One-Class Prototype Margin Learning.
    """
    def __init__(
        self,
        num_layers: int = 24,
        hidden_dim: int = 1024,
        proj_dim: int = 256,
        bottleneck_dim: int = 64,
        emb_dim: int = 128,
        use_layer_attention: bool = True,
        use_adapter: bool = True,
    ):
        super().__init__()
        self.use_layer_attention = use_layer_attention
        self.use_adapter = use_adapter

        self.layer_gate = nn.Linear(hidden_dim, 1)
        prior = torch.tensor([0.6 if 2 <= i <= 11 else -0.2 for i in range(num_layers)], dtype=torch.float32).unsqueeze(-1)
        self.layer_bias = nn.Parameter(prior)

        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
        )
        if use_adapter:
            self.variance_adapter = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, bottleneck_dim),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(bottleneck_dim, proj_dim),
            )
            nn.init.zeros_(self.variance_adapter[-1].weight)
            nn.init.zeros_(self.variance_adapter[-1].bias)

        self.emb_head = nn.Sequential(nn.Linear(proj_dim, emb_dim), nn.SiLU())
        self.classifier = nn.Linear(emb_dim, 2)
        self.last_layer_weights: Optional[torch.Tensor] = None

    def forward(self, mu_layers: torch.Tensor, sd_layers: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_layer_attention:
            alpha = torch.sigmoid(self.layer_gate(mu_layers) + self.layer_bias.unsqueeze(0))
            alpha = alpha / (alpha.sum(dim=1, keepdim=True) + 1e-7)
            self.last_layer_weights = alpha.squeeze(-1).detach()
            fm = (mu_layers * alpha).sum(dim=1)
            fs = (sd_layers * alpha).sum(dim=1)
        else:
            self.last_layer_weights = None
            fm, fs = mu_layers[:, -1, :], sd_layers[:, -1, :]

        h = self.proj(fm)
        if self.use_adapter:
            h = h + 0.50 * self.variance_adapter(fs)
        emb = self.emb_head(h)
        norm_emb = F.normalize(emb, p=2, dim=-1)
        logits = self.classifier(emb)
        return logits, norm_emb


def compute_oc_prototype_loss(norm_emb: torch.Tensor, labels: torch.Tensor, m_real: float = 0.85, m_spoof: float = 0.15) -> torch.Tensor:
    """One-Class Prototype Angular Margin Loss compacting multi-dialect bonafide speech."""
    bon_emb = norm_emb[labels == 1]
    spf_emb = norm_emb[labels == 0]
    if len(bon_emb) == 0 or len(spf_emb) == 0:
        return torch.tensor(0.0, device=norm_emb.device)
    proto = F.normalize(bon_emb.mean(dim=0, keepdim=True), p=2, dim=-1)
    cos_bon = (bon_emb @ proto.t()).squeeze(-1)
    cos_spf = (spf_emb @ proto.t()).squeeze(-1)
    return F.relu(m_real - cos_bon).mean() + F.relu(cos_spf - m_spoof).mean()
