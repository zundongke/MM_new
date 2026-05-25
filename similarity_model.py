"""Standalone similarity module for V-sim supervision.

This module is independent of the main ViVa diffusion model. It takes a
milestone_image and a proprioceptive state as inputs, encodes each via its
own light-weight tower, and outputs a scalar cosine similarity. Training
uses the ranked within-episode contrastive scheme described in idea.md:

    For each critical-step sample i with a real milestone:
      (1) Positive       sim(image_i, milestone_state_i)        -> target = 1.0
      (2) In-stage rank  sim(image_i, future_state_i)           -> target = adjacency_i
      (3) Same-episode   sim(image_i, neg_state_i_k)  k=1..K    -> hinge below margin
          negatives                                                (K out-of-stage frames
                                                                    from the SAME episode)

Image encoder: small CNN (no WAN VAE dependency). State encoder: 3-layer MLP.
Both produce L2-normalized embeddings so similarity is exactly cosine.
"""
from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageEncoder(nn.Module):
    """Compact CNN: [B, 3, H, W] -> [B, embed_dim] (L2-normed)."""

    def __init__(self, in_ch: int = 3, embed_dim: int = 128,
                 base_ch: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 5, stride=2, padding=2),
            nn.GroupNorm(8, base_ch), nn.GELU(),
            nn.Conv2d(base_ch, base_ch * 2, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_ch * 2), nn.GELU(),
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_ch * 4), nn.GELU(),
            nn.Conv2d(base_ch * 4, base_ch * 4, 3, stride=2, padding=1),
            nn.GroupNorm(8, base_ch * 4), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(base_ch * 4, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv(x.float()).flatten(1)
        return F.normalize(self.proj(h), dim=-1)


class ImageEncoderResNet(nn.Module):
    """Pretrained-ResNet image tower.

    Public input shape matches the ViVa model: [B, 3, H, W] in [0, 1].
    Pipeline: resize 256x256 -> center-crop 224x224 -> ImageNet normalization ->
    ResNet backbone (FC replaced with Identity, returning [B, rgb_dim]) ->
    Linear projection to `embed_dim` -> L2-normalize.

    The transform + backbone-setup mirror diffusion_policy's MultiImageObsEncoder
    (`model/vision/multi_image_obs_encoder.py`) and `get_resnet`
    (`model/vision/model_getter.py`), vendored here to keep this project
    self-contained (no `sys.path` hack, no external repo dependency).
    """

    _RGB_DIM = {"resnet18": 512, "resnet34": 512, "resnet50": 2048}
    _IMAGENET_MEAN = (0.485, 0.456, 0.406)
    _IMAGENET_STD = (0.229, 0.224, 0.225)

    def __init__(self, embed_dim: int = 128, resnet_name: str = "resnet18",
                 pretrained: bool = True):
        super().__init__()
        import torchvision
        import torchvision.transforms as T

        if resnet_name not in self._RGB_DIM:
            raise ValueError(f"resnet_name must be one of {list(self._RGB_DIM)}; got {resnet_name!r}")

        # vendored from diffusion_policy/model/vision/model_getter.py::get_resnet
        backbone_fn = getattr(torchvision.models, resnet_name)
        backbone = backbone_fn(weights="IMAGENET1K_V1" if pretrained else None)
        backbone.fc = nn.Identity()
        self.backbone = backbone

        # vendored from diffusion_policy MultiImageObsEncoder's per-rgb transform
        # pipeline (resize -> crop -> imagenet_norm). center-crop instead of
        # random-crop because we want deterministic inference.
        self.transform = nn.Sequential(
            T.Resize(size=(256, 256), antialias=True),
            T.CenterCrop(size=(224, 224)),
            T.Normalize(mean=list(self._IMAGENET_MEAN),
                        std=list(self._IMAGENET_STD)),
        )

        rgb_dim = self._RGB_DIM[resnet_name]
        self.proj = nn.Linear(rgb_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(self.transform(x.float()))   # [B, rgb_dim]
        return F.normalize(self.proj(feat), dim=-1)


class StateEncoder(nn.Module):
    """MLP: [..., state_dim] -> [..., embed_dim] (L2-normed)."""

    def __init__(self, state_dim: int = 14, embed_dim: int = 128,
                 hidden: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mlp(x.float()), dim=-1)


class SimilarityModule(nn.Module):
    """Standalone V-sim head.

    Inference:
        sim_module = SimilarityModule(embed_dim=128).cuda()
        score = sim_module.similarity(image, state)        # [B] in [-1, 1]

    Training:
        out = sim_module.compute_loss(
            milestone_image, milestone_state, future_state,
            neg_states, adjacency, mask)
        out['loss'].backward()
    """

    def __init__(self, embed_dim: int = 128, state_dim: int = 14,
                 base_ch: int = 32, neg_margin: float = 0.3,
                 image_encoder_kind: str = "cnn",
                 resnet_name: str = "resnet18",
                 resnet_pretrained: bool = True,
                 weight_pos: float = 1.0,
                 weight_adj: float = 1.0,
                 weight_neg: float = 1.0):
        super().__init__()
        if image_encoder_kind == "cnn":
            self.image_encoder = ImageEncoder(embed_dim=embed_dim, base_ch=base_ch)
        elif image_encoder_kind == "resnet":
            self.image_encoder = ImageEncoderResNet(
                embed_dim=embed_dim,
                resnet_name=resnet_name,
                pretrained=resnet_pretrained,
            )
        else:
            raise ValueError(f"image_encoder_kind must be 'cnn' or 'resnet', got {image_encoder_kind!r}")
        self.state_encoder = StateEncoder(state_dim=state_dim, embed_dim=embed_dim)
        self.neg_margin = float(neg_margin)
        self.embed_dim = embed_dim
        self.state_dim = state_dim
        self.image_encoder_kind = image_encoder_kind
        # Per-term loss weights. Set weight_neg=0 to disable the hinge negatives.
        self.weight_pos = float(weight_pos)
        self.weight_adj = float(weight_adj)
        self.weight_neg = float(weight_neg)

    def similarity(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Pairwise cosine similarity. image: [B,3,H,W], state: [B,state_dim]."""
        return (self.image_encoder(image) * self.state_encoder(state)).sum(-1)

    def compute_loss(
        self,
        milestone_image: torch.Tensor,   # [B, 3, H, W]
        milestone_state: torch.Tensor,   # [B, state_dim]
        target_state: torch.Tensor,      # [B, state_dim] — current state at this frame
        neg_states: torch.Tensor,        # [B, K, state_dim]
        adjacency: torch.Tensor,         # [B] ∈ [0,1], 1.0 at milestone_frame
        is_critical: torch.Tensor,       # [B] bool — frame is in the critical phase
        mask: torch.Tensor,              # [B] bool — which samples contribute (has_milestone)
    ) -> Dict[str, torch.Tensor]:
        """Per-frame target (sim.md):
            critical frame -> target sim = adjacency  (rises to 1.0 at milestone)
            ordinary frame -> target sim = 1.0        (uncontested high confidence)
        """
        device = milestone_image.device
        sel = mask.to(device=device, dtype=torch.bool)
        M = int(sel.sum().item())
        z = torch.zeros((), device=device, dtype=torch.float32)
        if M < 1:
            return {'loss': z, 'pos_loss': z, 'adj_loss': z, 'neg_loss': z,
                    'sim_pos_mean': z, 'sim_adj_mean': z, 'sim_neg_mean': z, 'M': 0}

        img = milestone_image[sel]
        ms = milestone_state[sel]
        ts = target_state[sel]
        ns = neg_states[sel]                                   # [M, K, state_dim]
        adj = adjacency[sel].to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
        ic = is_critical[sel].to(device=device, dtype=torch.bool)
        target = torch.where(ic, adj, torch.ones_like(adj))    # [M]

        e_img = self.image_encoder(img)                         # [M, D]
        e_ms = self.state_encoder(ms)                            # [M, D]
        e_ts = self.state_encoder(ts)                            # [M, D]
        K = ns.shape[1]
        e_ns = self.state_encoder(ns.reshape(M * K, -1)).reshape(M, K, -1)

        sim_ms = (e_img * e_ms).sum(-1)                          # [M]
        sim_ts = (e_img * e_ts).sum(-1)                          # [M]
        sim_ns = (e_img.unsqueeze(1) * e_ns).sum(-1)             # [M, K]

        pos_loss = F.mse_loss(sim_ms, torch.ones_like(sim_ms))
        adj_loss = F.mse_loss(sim_ts, target)
        if K > 0:
            neg_loss = F.relu(sim_ns - self.neg_margin).pow(2).mean()
        else:
            neg_loss = z

        loss = (self.weight_pos * pos_loss
                + self.weight_adj * adj_loss
                + self.weight_neg * neg_loss)
        return {
            'loss': loss,
            'pos_loss': pos_loss,
            'adj_loss': adj_loss,
            'neg_loss': neg_loss,
            'sim_pos_mean': sim_ms.detach().mean(),
            'sim_adj_mean': sim_ts.detach().mean(),
            'sim_neg_mean': sim_ns.detach().mean() if K > 0 else z,
            'M': M,
        }
