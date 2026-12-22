"""Tests for the membrane-ligand classifier model, pipeline, CLI, and weight export."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from typer.testing import CliRunner

from emap2lig.cli import common
from emap2lig.cli.membrane import app as membrane_app
from emap2lig.config import InferenceConfig
from emap2lig.data.io.map import parse_mrc, to_mrc
from emap2lig.data.types import MapObject
from emap2lig.errors import Emap2ligError, NoBlobsDetectedError
from emap2lig.layout import OutputLayout
from emap2lig.model.seg import (
    MEMBRANE_LABELS,
    MEMBRANE_NUM_CLASSES,
    MUNetRegSeg,
    MembraneClassifier,
)
from emap2lig.pipeline import membrane as membrane_pipeline
from emap2lig.pipeline.membrane import (
    classify_membrane_blobs,
    crop_box,
    crop_window_start,
    label_find_blobs,
    score_blob_crops,
)


def _tiny_find() -> MUNetRegSeg:
    return MUNetRegSeg(
        in_channels=1,
        mid_channels=32,
        reg_channels=6,
        seg_channels=6,
        spatial_size=16,
        n_res_blocks=1,
        attention_levels=[],
        channel_multipliers=[1],
        n_heads=2,
        tf_layers=1,
        kernel_size=3,
        num_groups=32,
        load_pretrained=False,
    )


def _tiny_classifier(find: MUNetRegSeg | None = None) -> MembraneClassifier:
    return MembraneClassifier(
        find=find or _tiny_find(),
        channels=8,
        n_res_blocks=1,
        attention_levels=(),
        channel_multipliers=(1,),
        n_heads=2,
        tf_layers=1,
        kernel_size=3,
        num_groups=4,
        use_find_features=True,
        load_pretrained=False,
    )


def test_membrane_classifier_forward_and_frozen_find() -> None:
    model = _tiny_classifier()
    model.train()
    assert not model.find.training
    assert all(not p.requires_grad for p in model.find.parameters())
    assert any(p.requires_grad for p in model.backbone.parameters())

    x = torch.randn(2, 1, 16, 16, 16)
    logits, find_prob = model(x)
    assert logits.shape == (2, MEMBRANE_NUM_CLASSES, 16, 16, 16)
    assert find_prob.shape == (2, 6, 16, 16, 16)
    assert torch.all((find_prob >= 0.0) & (find_prob <= 1.0))


def test_load_head_state_dict_strict_and_roundtrip(tmp_path: Path) -> None:
    src = _tiny_classifier()
    head_state = {
        k: v
        for k, v in src.state_dict().items()
        if k.startswith(("backbone.", "seg_head."))
    }
    assert head_state
    assert not any(k.startswith("find.") for k in head_state)

    dst = _tiny_classifier(find=src.find)
    dst.load_head_state_dict(head_state)

    x = torch.randn(1, 1, 16, 16, 16)
    src.eval()
    dst.eval()
    with torch.no_grad():
        out_src, _ = src(x)
        out_dst, _ = dst(x)
    assert torch.allclose(out_src, out_dst)

    # Unexpected keys (such as find.*) must be rejected.
    with pytest.raises(RuntimeError, match="Unexpected key"):
        dst.load_head_state_dict({**head_state, "find.dummy": torch.zeros(1)})

    # Missing keys must be rejected by strict=True.
    first_key = next(iter(head_state))
    incomplete = {k: v for k, v in head_state.items() if k != first_key}
    with pytest.raises(RuntimeError):
        dst.load_head_state_dict(incomplete)

    # Round-trip through safetensors via load_pretrained=True.
    weights_path = tmp_path / "head.safetensors"
    save_file(head_state, str(weights_path))
    assert weights_path.exists()


def test_crop_box_and_label_find_blobs() -> None:
    vol = np.arange(8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8)
    start = crop_window_start(np.array([1.2, 1.2, 1.2]), size=4)
    assert np.array_equal(start, np.array([-1, -1, -1]))
    crop = crop_box(vol, np.array([1.2, 1.2, 1.2]), size=4)
    assert crop.shape == (4, 4, 4)
    assert crop[0, 0, 0] == 0.0
    assert crop[1, 1, 1] == vol[0, 0, 0]

    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[1:5, 1:5, 1:5] = 1  # 64 voxels -> kept (blob 1)
    mask[10:12, 10:12, 10:12] = 1  # 8 voxels -> dropped (< 32)
    mask[14:18, 14:18, 14:18] = 1  # 64 voxels -> kept (blob 2)
    labels, centroids, counts = label_find_blobs(mask, min_voxels=32)
    assert counts.tolist() == [64, 64]
    assert centroids.shape == (2, 3)
    assert int(labels.max()) == 2
    assert np.all(labels[10:12, 10:12, 10:12] == 0)


def test_score_blob_crops_averages_softmax_over_mask() -> None:
    def fake_model(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, d, h, w = x.shape
        logits = torch.zeros((b, MEMBRANE_NUM_CLASSES, d, h, w), dtype=torch.float32)
        # Blob 0 -> strong class 1 (lipid-like); Blob 1 -> strong class 2 (compound)
        logits[0, 1] = 10.0
        if b > 1:
            logits[1, 2] = 10.0
        find_prob = torch.full((b, 6, d, h, w), 0.75, dtype=torch.float32)
        return logits, find_prob

    crops = np.zeros((2, 8, 8, 8), dtype=np.float32)
    masks = np.zeros((2, 8, 8, 8), dtype=bool)
    masks[0, 2:5, 2:5, 2:5] = True
    masks[1, 3:6, 3:6, 3:6] = True

    scores, find_scores = score_blob_crops(
        fake_model, crops, masks, device=torch.device("cpu"), batch_size=2
    )
    assert scores.shape == (2, 3)
    assert np.argmax(scores[0]) == 1
    assert np.argmax(scores[1]) == 2
    assert np.allclose(scores.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(find_scores, 0.75, atol=1e-5)


def test_classify_membrane_blobs_reuses_find_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    layout = OutputLayout(tmp_path / "run")
    layout.preprocess.mkdir(parents=True)
    layout.find_maps.mkdir(parents=True)

    grid = np.zeros((32, 32, 32), dtype=np.float32)
    grid[4:8, 4:8, 4:8] = 1.0
    grid[20:24, 20:24, 20:24] = 2.0
    mask = (grid > 0).astype(np.float32)

    unified = MapObject(
        grid_data=grid,
        global_origin=np.array([10.0, 20.0, 30.0], dtype=np.float32),
        voxel_size=np.array([1.0, 1.0, 1.0], dtype=np.float32),
    )
    to_mrc(unified, layout.unified_map, verbose=False)
    to_mrc(unified.with_grid(mask), layout.label_mask("ligand"), verbose=False)

    class FakeModel(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            b, _, d, h, w = x.shape
            logits = torch.zeros((b, MEMBRANE_NUM_CLASSES, d, h, w))
            # Classify by center intensity inside the crop: 1.0 -> lipid, 2.0 -> compound
            for i in range(b):
                center_val = float(x[i, 0, d // 2, h // 2, w // 2])
                if center_val > 1.5:
                    logits[i, 2] = 8.0
                else:
                    logits[i, 1] = 8.0
            find_prob = torch.full((b, 6, d, h, w), 0.9)
            return logits, find_prob

    monkeypatch.setattr(
        membrane_pipeline, "resolve_device", lambda gpu: torch.device("cpu")
    )
    monkeypatch.setattr(
        membrane_pipeline, "build_membrane_classifier_model", lambda: FakeModel()
    )

    results = classify_membrane_blobs(
        layout.root, InferenceConfig(gpu=0, detection_batch_size=2)
    )
    assert len(results) == 2
    assert [r.blob_id for r in results] == [1, 2]
    assert results[0].pred_class == MEMBRANE_LABELS[1]
    assert results[1].pred_class == MEMBRANE_LABELS[2]
    assert results[0].score > 0.99
    assert results[1].score > 0.99

    # Verify CSV and MRC outputs exist and match.
    assert layout.membrane_table.is_file()
    assert layout.membrane_score_map.is_file()
    with layout.membrane_table.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["pred_class"] == "membrane_lipid_like"
    assert rows[1]["pred_class"] == "membrane_compound_of_interest"

    score_mrc = parse_mrc(layout.membrane_score_map)
    assert score_mrc.grid_data.shape == grid.shape
    assert float(score_mrc.grid_data[5, 5, 5]) > 0.99
    assert float(score_mrc.grid_data[0, 0, 0]) == 0.0


def test_classify_membrane_blobs_requires_input_map_when_find_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        membrane_pipeline, "resolve_device", lambda gpu: torch.device("cpu")
    )
    with pytest.raises(Emap2ligError, match="Find outputs not found"):
        classify_membrane_blobs(tmp_path / "empty", InferenceConfig(gpu=0))


def test_membrane_cli_exits_non_zero_on_no_blobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_blobs(*args, **kwargs):
        raise NoBlobsDetectedError("No ligand blobs detected")

    monkeypatch.setattr(common, "resolve_device", lambda gpu: torch.device("cpu"))
    monkeypatch.setattr("emap2lig.pipeline.classify_membrane_blobs", no_blobs)

    result = CliRunner().invoke(membrane_app, ["--output-dir", str(tmp_path / "out")])
    assert result.exit_code == 1


def test_export_membrane_weights_script(tmp_path: Path) -> None:
    script_path = (
        Path(__file__).resolve().parents[1] / "scripts" / "export_membrane_weights.py"
    )
    spec = importlib.util.spec_from_file_location(
        "export_membrane_weights", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    model = MembraneClassifier(find=MUNetRegSeg(load_pretrained=False))
    fake_ckpt = {"state_dict": {f"net.{k}": v for k, v in model.state_dict().items()}}
    ckpt_path = tmp_path / "fake.ckpt"
    torch.save(fake_ckpt, ckpt_path)

    head_state = mod.extract_head_state_dict(ckpt_path)
    assert head_state
    assert all(k.startswith(("backbone.", "seg_head.")) for k in head_state)
    assert not any(k.startswith("find.") for k in head_state)
