# Membrane Ligand Classifier

Optional post-Find classifier for membrane protein cryo-EM maps. It runs a
lightweight 3D U-Net head on top of the frozen **Emap2lig-Find** backbone to
classify each detected ligand density blob into three classes:

| Class | Meaning |
|-------|---------|
| `background` | Non-membrane / soluble ligand or background / non-target density |
| `membrane_lipid_like` | Lipid-like membrane-associated ligand (lipids, sterols, detergents, micelle/bilayer lipids) |
| `membrane_compound_of_interest` | Membrane-associated small-molecule compound of interest (e.g. drugs, cofactors) |

For each 26-connected Find blob (`>= 32` voxels), the classifier extracts a 64³
density window centred on the blob centroid and averages the per-voxel 3-class
softmax probabilities over the blob voxels.

## Command

Run on an existing Find output directory (reuses `preprocess/unified.mrc` and
`find_maps/ligand_mask.mrc`):

```bash
emap2lig-membrane --output-dir outputs_map
```

Or run directly from a cryo-EM map (automatically runs Find first if needed):

```bash
emap2lig-membrane \
  --input-map map.mrc \
  --output-dir outputs_map \
  --emdb-id 30556
```

From a clone, prefix with `uv run`:

```bash
uv run emap2lig-membrane --input-map map.mrc --output-dir outputs_map
```

## Options

| Option | Description |
|--------|-------------|
| `--output-dir` | Pipeline output directory (default: `./output`). Reuses existing Find outputs if present. |
| `--input-map` | Path to cryo-EM map (`.map.gz`, `.mrc`). Required if Find has not been run in `--output-dir`. |
| `--gpu` | Accelerator device ID (default: `0`). Linux uses CUDA; macOS uses MPS device `0`. |
| `--detection-batch-size` | Batch size for Find sliding-window inference and membrane blob scoring (default: `16`). |
| `--emdb-id` | EMDB ID for contour level lookup when running Find. |
| `--contour-level` | Manual contour level (overrides EMDB lookup). |

Local inference supports Linux/CUDA and macOS/MPS. CPU inference is not
supported.

## Python API

```python
from emap2lig import InferenceConfig, classify_membrane_blobs

cfg = InferenceConfig(gpu=0, detection_batch_size=8)
results = classify_membrane_blobs(
    output_dir="outputs_map",
    cfg=cfg,
    input_map="map.mrc",  # optional if Find outputs already exist
    emdb_id="30556",
)
for row in results:
    print(row.blob_id, row.pred_class, f"{row.score:.3f}")
```

## Outputs

Saved under `<output-dir>/membrane/`:

```text
membrane/
├── membrane_blobs.csv   # per-blob probabilities and predicted class
└── membrane_score.mrc   # full-map MRC painted with score = p_lipid_like + p_compound_of_interest
```

`membrane_blobs.csv` columns:

| Column | Description |
|--------|-------------|
| `blob_id` | 1-based blob ID matching `find_blobs/blob_{blob_id}.npz` |
| `n_voxels` | Total voxel count of the blob |
| `n_voxels_in_crop` | Blob voxels inside the 64³ classification window |
| `score` | Combined membrane-ligand probability (`p_lipid_like + p_compound_of_interest`) |
| `p_background` | Mean softmax probability for `background` |
| `p_lipid_like` | Mean softmax probability for `membrane_lipid_like` |
| `p_compound_of_interest` | Mean softmax probability for `membrane_compound_of_interest` |
| `pred_class` | Argmax class (`background`, `membrane_lipid_like`, or `membrane_compound_of_interest`) |
| `find_ligand_prob` | Mean Find ligand probability over the blob inside the crop |
| `centroid_z`, `centroid_y`, `centroid_x` | Blob centroid in voxel coordinates |
| `world_x`, `world_y`, `world_z` | Blob centroid in Ångström world coordinates |

## Model weights & license

Head weights (`emap2lig-membrane-v0.0.1.safetensors`, ~20 MB) download
automatically on first run from [KiharaLab/Emap2lig](https://huggingface.co/KiharaLab/Emap2lig)
and reuse the frozen Find backbone (`emap2lig-find-v0.0.1.safetensors`).

Like the main Emap2lig weights, the membrane classifier weights are distributed
under the **Academic and Non-Profit Research License** (free for academic and
non-commercial research use only; commercial use is not permitted without
permission). See [WEIGHT_LICENSE.md](../WEIGHT_LICENSE.md) and [Model weights](models.md).
