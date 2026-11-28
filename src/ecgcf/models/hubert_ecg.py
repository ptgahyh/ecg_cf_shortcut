"""HuBERT-ECG (small) as a third, pretrained Transformer classifier.

HuBERT-ECG (Coppola et al., medRxiv 2024; https://huggingface.co/Edoardo-Coppola/hubert-ecg-small) is a
self-supervised ECG foundation model: a HuBERT encoder (5-layer convolutional feature encoder, 8 Transformer
layers, hidden size 512, 30.2 M parameters in the encoder) pretrained on 9.1 M 12-lead ECGs. Its input is ONE sequence: the
12 leads of a 5 s window at 100 Hz, concatenated lead after lead (12 x 500 = 6000 samples). Weights:
CC BY-NC 4.0 (non-commercial research use).

Here a 10 s, 100 Hz record (12 x 1000) is cut into two 5 s windows, each window is flattened and encoded,
the frame embeddings are mean-pooled over time and over the two windows, and a linear head gives the logits.

Loading does NOT use the authors' remote code (`trust_remote_code`): the checkpoint is a standard
`transformers.HubertModel` plus two pretraining-only heads (`final_proj`, `label_embedding`) that are
dropped. The architecture below is copied from the published config.json. For fine-tuning we follow the
authors' recipe: convolutional feature encoder frozen, dropout / layer-drop / SpecAugment masking off.

Property that matters for the audit: the first convolution has no bias and is followed by GroupNorm with
one group per channel, so the network is (up to the norm epsilon) INVARIANT TO A GLOBAL GAIN of the input.
It cannot learn the planted amplitude shortcut, and the amplitude probe should read ~0 for it.
"""
from __future__ import annotations

import torch
import torch.nn as nn

HF_REPO = "Edoardo-Coppola/hubert-ecg-small"
WIN = 500          # samples per window (5 s at 100 Hz)
LEADS = 12

# hubert-ecg-small config.json (transformers 4.38.1), pretraining-only fields left out
HUBERT_ECG_SMALL = dict(
    hidden_size=512, num_hidden_layers=8, num_attention_heads=8, intermediate_size=2048, hidden_act="gelu",
    feat_extract_norm="group", feat_extract_activation="gelu", conv_dim=(512,) * 5,
    conv_kernel=(10, 3, 3, 2, 2), conv_stride=(4, 2, 2, 2, 2), conv_bias=False,
    num_conv_pos_embeddings=128, num_conv_pos_embedding_groups=16, do_stable_layer_norm=False,
    layer_norm_eps=1e-5,
)


def _config(dropout: float = 0.0):
    from transformers import HubertConfig
    return HubertConfig(**HUBERT_ECG_SMALL, hidden_dropout=dropout, attention_dropout=dropout,
                        activation_dropout=dropout, feat_proj_dropout=dropout, final_dropout=dropout,
                        layerdrop=0.0, apply_spec_augment=False, mask_time_prob=0.0, mask_feature_prob=0.0)


def pretrained_path(weights: str | None = None) -> str:
    """Local folder with config.json + model.safetensors: `weights` if given (offline copy), else the HF cache
    (downloads ~122 MB once)."""
    if weights:
        return weights
    from huggingface_hub import snapshot_download
    return snapshot_download(HF_REPO, allow_patterns=["config.json", "model.safetensors"])


class HuBERTECGClassifier(nn.Module):
    """x: (B, 12, L) with L a multiple of 500 (100 Hz). Returns (B, n_classes) logits."""

    max_batch = 64   # inference batch cap: a 6 GB GPU runs out of memory at the CNNs' batch of 256

    def __init__(self, in_ch: int = 12, n_classes: int = 5, dropout: float = 0.0, pretrained: bool = False,
                 weights: str | None = None, freeze_feature_encoder: bool = True):
        super().__init__()
        if in_ch != LEADS:
            raise ValueError(f"HuBERT-ECG expects {LEADS} leads, got {in_ch}")
        from transformers import HubertModel
        cfg = _config(0.0)
        if pretrained:
            # explicit config: the repo's config.json names a custom model_type; unused pretraining heads are skipped
            self.encoder = HubertModel.from_pretrained(pretrained_path(weights), config=cfg)
        else:
            self.encoder = HubertModel(cfg)
        if freeze_feature_encoder:
            self.encoder.feature_extractor._freeze_parameters()
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(cfg.hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        if L % WIN:
            raise ValueError(f"record length {L} is not a multiple of {WIN} samples (5 s at 100 Hz)")
        n = L // WIN
        # (B, C, n, WIN) -> (B, n, C, WIN) -> (B*n, C*WIN): each window's 12 leads one after another
        w = x.reshape(B, C, n, WIN).permute(0, 2, 1, 3).reshape(B * n, C * WIN)
        h = self.encoder(w).last_hidden_state.mean(1)          # (B*n, hidden)
        h = h.reshape(B, n, -1).mean(1)
        return self.head(self.drop(h))

    def param_groups(self, lr: float, head_lr: float | None, wd: float):
        """Encoder at the small fine-tuning rate, head at a larger one (frozen conv encoder excluded)."""
        enc = [p for p in self.encoder.parameters() if p.requires_grad]
        head = list(self.head.parameters())
        return [{"params": enc, "lr": lr, "weight_decay": wd},
                {"params": head, "lr": head_lr or lr, "weight_decay": wd}]


def available() -> bool:
    try:
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False

