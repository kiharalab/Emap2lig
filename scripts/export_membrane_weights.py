#!/usr/bin/env python3
"""Extract head-only membrane classifier weights from a Lightning checkpoint.

Converts a ``MembraneModel`` Lightning ``.ckpt`` (with ``net.backbone.*`` and
``net.seg_head.*`` keys) into a head-only ``.safetensors`` file ready to upload
to ``KiharaLab/Emap2lig`` on Hugging Face Hub.

Usage:
    uv run python scripts/export_membrane_weights.py \\
        --checkpoint /path/to/best.ckpt \\
        --output emap2lig-membrane-v0.0.1.safetensors
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

from emap2lig.model.seg import MUNetRegSeg, MembraneClassifier

HEAD_PREFIXES = ("backbone.", "seg_head.")


def extract_head_state_dict(checkpoint_path: Path) -> dict[str, torch.Tensor]:
    """Extract ``backbone.*`` and ``seg_head.*`` tensors from a Lightning checkpoint."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = payload["state_dict"] if "state_dict" in payload else payload
    head_state: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        clean = key.removeprefix("net.")
        if clean.startswith(HEAD_PREFIXES):
            head_state[clean] = value.detach().cpu().contiguous()
    if not head_state:
        raise ValueError(
            f"No membrane head weights ({HEAD_PREFIXES}) found in {checkpoint_path}"
        )
    # Validate strict key & shape compatibility with MembraneClassifier.
    model = MembraneClassifier(find=MUNetRegSeg(load_pretrained=False))
    model.load_head_state_dict(head_state)
    return head_state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Lightning .ckpt path"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("emap2lig-membrane-v0.0.1.safetensors"),
        help="Output .safetensors path",
    )
    args = parser.parse_args()

    head_state = extract_head_state_dict(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(head_state, str(args.output))
    size_mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Wrote {len(head_state)} tensors ({size_mb:.2f} MiB) to {args.output}")


if __name__ == "__main__":
    main()
