"""Membrane-ligand classifier head on top of a frozen Emap2lig-Find model.

The frozen Find U-Net (:class:`MUNetRegSeg`) runs on a ligand-centred 64³
density crop. Its decoder features (32 ch) and 6 sigmoid class maps, together
with the raw density, feed a second U-Net (:class:`MUNetBackbone` +
:class:`SegHead`) that classifies every voxel into three classes:

- ``0``: ``background``
- ``1``: ``membrane_lipid_like``
- ``2``: ``membrane_compound_of_interest``
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from safetensors.torch import load_file
from torch import nn

from ...utils.weights import MEMBRANE_WEIGHTS, WEIGHTS_REPO_ID, fetch_weights
from .model import MUNetRegSeg, SegHead
from .munet import MUNetBackbone

MEMBRANE_LABELS: tuple[str, ...] = (
    "background",
    "membrane_lipid_like",
    "membrane_compound_of_interest",
)
MEMBRANE_NUM_CLASSES = len(MEMBRANE_LABELS)


class MembraneClassifier(nn.Module):
    """Frozen Find backbone + 3-class membrane-ligand U-Net head."""

    labels: tuple[str, ...] = MEMBRANE_LABELS
    num_classes: int = MEMBRANE_NUM_CLASSES

    def __init__(
        self,
        find: MUNetRegSeg,
        channels: int = 32,
        n_res_blocks: int = 1,
        attention_levels: Sequence[int] = (2,),
        channel_multipliers: Sequence[int] = (1, 2, 4),
        n_heads: int = 4,
        tf_layers: int = 1,
        kernel_size: int = 5,
        num_groups: int = 32,
        use_find_features: bool = True,
        load_pretrained: bool = False,
        repo_id: str = WEIGHTS_REPO_ID,
        filename: str = MEMBRANE_WEIGHTS,
    ) -> None:
        super().__init__()
        self.find = find
        self.find.requires_grad_(False)
        self.find.eval()
        self.use_find_features = use_find_features

        in_channels = len(find.labels)
        if use_find_features:
            in_channels += find.backbone.channels

        self.backbone = MUNetBackbone(
            in_channels=in_channels,
            channels=channels,
            n_res_blocks=n_res_blocks,
            attention_levels=list(attention_levels),
            channel_multipliers=list(channel_multipliers),
            n_heads=n_heads,
            tf_layers=tf_layers,
            kernel_size=kernel_size,
            num_groups=num_groups,
        )
        self.seg_head = SegHead(channels, MEMBRANE_NUM_CLASSES, num_groups=num_groups)

        if load_pretrained:
            model_path = fetch_weights(filename, repo_id)
            self.load_head_state_dict(load_file(model_path))

    def load_head_state_dict(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        """Load head-only weights (``backbone.*`` and ``seg_head.*``) strictly."""
        backbone_state: dict[str, torch.Tensor] = {}
        seg_head_state: dict[str, torch.Tensor] = {}
        unexpected: list[str] = []
        for key, value in state_dict.items():
            if key.startswith("backbone."):
                backbone_state[key.removeprefix("backbone.")] = value
            elif key.startswith("seg_head."):
                seg_head_state[key.removeprefix("seg_head.")] = value
            else:
                unexpected.append(key)
        if unexpected:
            raise RuntimeError(
                f"Unexpected key(s) in membrane head state_dict: {unexpected[:5]}"
            )
        self.backbone.load_state_dict(backbone_state, strict=True)
        self.seg_head.load_state_dict(seg_head_state, strict=True)

    def train(self, mode: bool = True) -> MembraneClassifier:
        super().train(mode)
        self.find.eval()
        return self

    @torch.no_grad()
    def find_outputs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Find decoder features ``[B, C, ...]`` and sigmoid probs ``[B, 6, ...]``."""
        feat = self.find.backbone(x)
        return feat, torch.sigmoid(self.find.seg_head(feat))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(class logits [B, 3, ...], Find probabilities [B, 6, ...])``."""
        feat, prob = self.find_outputs(x)
        inp = torch.cat([feat, prob], dim=1) if self.use_find_features else prob
        return self.seg_head(self.backbone(inp, x_original=x)), prob
