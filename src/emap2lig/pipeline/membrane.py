"""Membrane-ligand classification for Find blobs.

Scores each 26-connected Find ligand blob (``>= 32`` voxels) with the 3-class
:class:`~emap2lig.model.seg.MembraneClassifier` head on a 64³ density window
centred on the blob centroid:

- ``background`` (class 0)
- ``membrane_lipid_like`` (class 1)
- ``membrane_compound_of_interest`` (class 2)

Writes ``membrane/membrane_blobs.csv`` and ``membrane/membrane_score.mrc``.
"""

from __future__ import annotations

import csv
import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from ..config import DETECTION_SPATIAL_SIZE, InferenceConfig
from ..data.io.map import parse_mrc, to_mrc
from ..errors import Emap2ligError, NoBlobsDetectedError
from ..layout import OutputLayout
from ..model.pretrained import build_membrane_classifier_model
from ..model.seg import MEMBRANE_LABELS, MEMBRANE_NUM_CLASSES
from ..progress import ProgressCallback, emit
from ..utils.device import resolve_device
from ..utils.runtime import configure_runtime
from .detect import MIN_BLOB_VOXELS, detect_ligand_objects

logger = logging.getLogger(__name__)

_CONNECTIVITY_26 = np.ones((3, 3, 3), dtype=bool)


@dataclass(frozen=True)
class MembraneBlobResult:
    """Membrane-ligand classification result for one Find blob."""

    blob_id: int
    n_voxels: int
    n_voxels_in_crop: int
    score: float  # p_lipid_like + p_compound_of_interest
    p_background: float
    p_lipid_like: float
    p_compound_of_interest: float
    pred_class: str
    find_ligand_prob: float
    centroid_z: float
    centroid_y: float
    centroid_x: float
    world_x: float
    world_y: float
    world_z: float


def crop_window_start(center: np.ndarray, size: int) -> np.ndarray:
    """Return the ``(z, y, x)`` start index of a cubic crop centred on *center*."""
    return np.round(np.asarray(center, dtype=np.float64)).astype(np.int64) - size // 2


def crop_box(volume: np.ndarray, center: np.ndarray, size: int) -> np.ndarray:
    """Extract a ``size³`` box centred on *center* (voxel index), zero-padded at edges."""
    start = crop_window_start(center, size)
    out = np.zeros((size, size, size), dtype=volume.dtype)
    src_lo = np.maximum(start, 0)
    src_hi = np.minimum(start + size, volume.shape)
    if np.any(src_hi <= src_lo):
        return out
    dst_lo = src_lo - start
    dst_hi = dst_lo + (src_hi - src_lo)
    out[tuple(slice(int(lo), int(hi)) for lo, hi in zip(dst_lo, dst_hi))] = volume[
        tuple(slice(int(lo), int(hi)) for lo, hi in zip(src_lo, src_hi))
    ]
    return out


def label_find_blobs(
    pred_mask: np.ndarray, min_voxels: int = MIN_BLOB_VOXELS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Label 26-connected Find blobs and drop components smaller than *min_voxels*.

    Component ordering matches :func:`emap2lig.pipeline.detect._split_blobs`, so
    ``blob_id`` ``1..K`` corresponds 1-to-1 with ``find_blobs/blob_<i>.npz``.

    Returns:
        ``(labels, centroids_zyx, counts)`` with shapes ``(D, H, W)``, ``(K, 3)``,
        and ``(K,)``.
    """
    binary = pred_mask > 0
    raw, n = ndimage.label(binary, structure=_CONNECTIVITY_26)
    if n == 0:
        return (
            raw.astype(np.int32),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
        )
    sizes = np.bincount(raw.ravel())[1:]
    keep = np.flatnonzero(sizes >= min_voxels) + 1
    labels = np.zeros(raw.shape, dtype=np.int32)
    if keep.size == 0:
        return (
            labels,
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.int64),
        )
    for new_id, old_id in enumerate(keep, start=1):
        labels[raw == old_id] = new_id
    centroids = np.asarray(
        ndimage.center_of_mass(binary, labels, index=np.arange(1, keep.size + 1)),
        dtype=np.float64,
    )
    counts = sizes[keep - 1].astype(np.int64)
    return labels, centroids.reshape(-1, 3), counts


def _world_xyz(
    origin_xyz: np.ndarray, voxel_size: np.ndarray, z: float, y: float, x: float
) -> tuple[float, float, float]:
    ox, oy, oz = (float(v) for v in origin_xyz)
    vx, vy, vz = (float(v) for v in voxel_size)
    return (ox + x * vx, oy + y * vy, oz + z * vz)


def write_membrane_table(path: Path, rows: Sequence[MembraneBlobResult]) -> None:
    """Write per-blob membrane classification results to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    field_names = [f.name for f in fields(MembraneBlobResult)]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


@torch.inference_mode()
def score_blob_crops(
    model: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    density_crops: np.ndarray,
    blob_masks: np.ndarray,
    device: torch.device,
    batch_size: int,
    on_progress: ProgressCallback | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the membrane classifier on stacked 64³ crops in FP32.

    Args:
        model: Maps density ``[B, 1, S, S, S]`` to ``(logits [B, 3, ...], find_probs [B, 6, ...])``.
        density_crops: ``[N, 64, 64, 64]`` float32 density windows.
        blob_masks: Boolean ``[N, 64, 64, 64]`` blob voxel masks inside each crop.
        device: Target accelerator (CUDA or MPS; CPU allowed in tests).
        batch_size: Forward batch size.
        on_progress: Optional progress callback.

    Returns:
        ``(probs, find_ligand_prob)`` with shapes ``[N, 3]`` and ``[N]``.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    n = int(density_crops.shape[0])
    scores = np.full((n, MEMBRANE_NUM_CLASSES), np.nan, dtype=np.float64)
    find_scores = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return scores, find_scores

    crops = torch.from_numpy(
        np.ascontiguousarray(density_crops[:, None], dtype=np.float32)
    )
    if device.type == "cuda":
        crops = crops.pin_memory()

    emit(on_progress, "classify_membrane", 0, n, f"Scoring {n} ligand blobs")
    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        x = crops[start:stop].to(
            device=device, dtype=torch.float32, non_blocking=(device.type == "cuda")
        )
        logits, find_prob = model(x)
        p = torch.softmax(logits.float(), dim=1).cpu().numpy()
        find_lig = find_prob[:, -1].float().cpu().numpy()
        for i, crop_i in enumerate(range(start, stop)):
            mask = blob_masks[crop_i]
            if not mask.any():
                continue
            scores[crop_i] = p[i][:, mask].mean(axis=1)
            find_scores[crop_i] = float(find_lig[i][mask].mean())
        emit(
            on_progress,
            "classify_membrane",
            stop,
            n,
            f"Classified {stop}/{n} blobs",
        )
    return scores, find_scores


def classify_membrane_blobs(
    output_dir: Path | str,
    cfg: InferenceConfig,
    input_map: Path | str | None = None,
    emdb_id: str | None = None,
    batch_size: int | None = None,
    on_progress: ProgressCallback | None = None,
) -> list[MembraneBlobResult]:
    """Classify Find ligand blobs into background, lipid-like, or compound of interest.

    If *output_dir* already contains Find outputs (``preprocess/unified.mrc``
    and ``find_maps/ligand_mask.mrc``), those are reused directly. Otherwise
    *input_map* must be provided and :func:`detect_ligand_objects` runs first.

    Writes ``membrane/membrane_blobs.csv`` and ``membrane/membrane_score.mrc``
    under *output_dir*.

    Args:
        output_dir: Pipeline output directory.
        cfg: Runtime options.
        input_map: Optional cryo-EM map path (required if Find has not run yet).
        emdb_id: Optional EMDB accession for contour lookup when running Find.
        batch_size: Forward batch size (defaults to ``cfg.detection_batch_size``).
        on_progress: Optional progress callback.

    Returns:
        Per-blob :class:`MembraneBlobResult` list ordered by ``blob_id``.

    Raises:
        Emap2ligError: If Find outputs are missing and *input_map* is ``None``.
        NoBlobsDetectedError: If the ligand mask contains no usable blobs.
    """
    layout = OutputLayout(Path(output_dir))
    configure_runtime()
    device = resolve_device(cfg.gpu)

    has_find = layout.unified_map.exists() and layout.label_mask("ligand").exists()
    if not has_find:
        if input_map is None:
            raise Emap2ligError(
                f"Find outputs not found under {layout.root}; pass --input-map "
                "or run Find (detect_ligand_objects) first"
            )
        detect_ligand_objects(
            input_map,
            output_dir,
            cfg,
            emdb_id=emdb_id,
            on_progress=on_progress,
        )

    unified = parse_mrc(layout.unified_map)
    ligand_mask = parse_mrc(layout.label_mask("ligand"))
    density = np.asarray(unified.grid_data, dtype=np.float32)

    blob_labels, centroids, counts = label_find_blobs(
        ligand_mask.grid_data, min_voxels=MIN_BLOB_VOXELS
    )
    n_blobs = int(counts.shape[0])
    if n_blobs == 0:
        raise NoBlobsDetectedError("No ligand blobs detected")

    crop_size = DETECTION_SPATIAL_SIZE
    density_crops = np.empty(
        (n_blobs, crop_size, crop_size, crop_size), dtype=np.float32
    )
    blob_masks = np.empty((n_blobs, crop_size, crop_size, crop_size), dtype=bool)
    for i, centroid in enumerate(centroids):
        density_crops[i] = crop_box(density, centroid, crop_size)
        blob_masks[i] = (
            crop_box((blob_labels == i + 1).astype(np.uint8), centroid, crop_size) > 0
        )

    logger.info("Initializing Emap2lig membrane classifier model")
    emit(on_progress, "classify_membrane", 0, n_blobs, "Loading membrane classifier")
    model = build_membrane_classifier_model()
    model.to(device)
    model.eval()

    effective_batch = batch_size if batch_size is not None else cfg.detection_batch_size
    scores, find_scores = score_blob_crops(
        model,
        density_crops,
        blob_masks,
        device=device,
        batch_size=effective_batch,
        on_progress=on_progress,
    )

    score_map = np.zeros(density.shape, dtype=np.float32)
    results: list[MembraneBlobResult] = []
    for i in range(n_blobs):
        blob_id = i + 1
        p_bg, p_lip, p_comp = (float(v) for v in scores[i])
        score = p_lip + p_comp
        if not np.isnan(score):
            score_map[blob_labels == blob_id] = np.float32(score)
        pred_class = (
            "unscored"
            if np.isnan(score)
            else MEMBRANE_LABELS[int(np.argmax(scores[i]))]
        )
        cz, cy, cx = (float(v) for v in centroids[i])
        wx, wy, wz = _world_xyz(unified.global_origin, unified.voxel_size, cz, cy, cx)
        results.append(
            MembraneBlobResult(
                blob_id=blob_id,
                n_voxels=int(counts[i]),
                n_voxels_in_crop=int(blob_masks[i].sum()),
                score=score,
                p_background=p_bg,
                p_lipid_like=p_lip,
                p_compound_of_interest=p_comp,
                pred_class=pred_class,
                find_ligand_prob=float(find_scores[i]),
                centroid_z=cz,
                centroid_y=cy,
                centroid_x=cx,
                world_x=wx,
                world_y=wy,
                world_z=wz,
            )
        )

    layout.membrane.mkdir(parents=True, exist_ok=True)
    write_membrane_table(layout.membrane_table, results)
    to_mrc(unified.with_grid(score_map), layout.membrane_score_map, verbose=False)
    logger.info(
        f"Classified {n_blobs} blobs → {layout.membrane_table} and {layout.membrane_score_map}"
    )
    return results
