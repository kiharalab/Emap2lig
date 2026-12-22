<p align="center">
  <img src="https://github.com/kiharalab/Emap2lig/raw/main/assets/emap2lig-logo-sm.png" alt="Emap2lig" width="180" />
</p>

[![PyPI](https://img.shields.io/pypi/v/emap2lig)](https://pypi.org/project/emap2lig/)
[![Kihara Lab](https://img.shields.io/badge/Kihara%20Lab-Purdue%20University-B1810B)](https://kiharalab.org/)
[![Emap2lig-Find](https://img.shields.io/badge/Emap2lig--Find-Web-4CAF50?logo=web&logoColor=white)](https://em.kiharalab.org/algorithm/Emap2lig-Find)
[![Emap2lig-Build](https://img.shields.io/badge/Emap2lig--Build-Web-4CAF50?logo=web&logoColor=white)](https://em.kiharalab.org/algorithm/Emap2lig-Build)
[![HuggingFace Model](https://img.shields.io/badge/Model%20Weights-HuggingFace-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/KiharaLab/Emap2lig)
[![Ask DeepWiki](https://img.shields.io/badge/Ask-DeepWiki-1F6FEB)](https://deepwiki.com/kiharalab/Emap2lig)
<br/>
[![Python 3.12–3.14](https://img.shields.io/badge/Python-3.12--3.14-3776AB?logo=python&logoColor=white)](https://docs.python.org/3/)
[![CUDA](https://img.shields.io/badge/Linux-CUDA%2012%2F13-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![MPS](https://img.shields.io/badge/macOS-MPS-000000?logo=apple&logoColor=white)](https://developer.apple.com/metal/pytorch/)

Official Emap2lig inference pipeline for finding ligand density blobs and building atomic ligand structures in cryo-EM maps.

- Stage 1 (**Find**): segment ligand density blobs from cryo-EM maps.
- Stage 2 (**Build**): generate ligand atomic coordinates from blobs.

<div align="center">
  <img
    src="https://github.com/kiharalab/Emap2lig/raw/main/assets/emap2lig-workflow-sm.png"
    alt="Emap2lig workflow: cryo-EM map to Find (ligand blobs) to Build (atomic structures)"
    width="800"
  />
</div>

> [!IMPORTANT]
> Local inference requires a supported accelerator: **Linux + NVIDIA CUDA** or
> **macOS + Apple MPS**. CPU inference is not supported.
>
> **No GPU?** Use the free [KiharaLab web server](https://em.kiharalab.org/algorithm/Emap2lig-Find) instead.

## Latest release

**v0.9.0** adds the 3-class **Membrane Ligand Classifier** (`emap2lig-membrane`
CLI and `classify_membrane_blobs` Python API) for separating lipid-like membrane
ligands, compounds of interest, and background density on top of frozen
Emap2lig-Find.
See the [changelog](CHANGELOG.md) for release history.

## Usage

| Path | GPU | Install |
|------|-----|---------|
| [KiharaLab Web Server](#kiharalab-web-server) | No | None |
| [Local](#local) — CLI, Web GUI, or Agent Skill | Linux/CUDA or macOS/MPS | See below |

### KiharaLab Web Server

No installation or GPU. Upload a map on **Find**, then run **Build** with your ligands.

| Stage | URL |
|-------|-----|
| **Find** | [em.kiharalab.org/algorithm/Emap2lig-Find](https://em.kiharalab.org/algorithm/Emap2lig-Find) |
| **Build** | [em.kiharalab.org/algorithm/Emap2lig-Build](https://em.kiharalab.org/algorithm/Emap2lig-Build) |

Details: [docs/web-server.md](docs/web-server.md)

### Local

#### Hardware requirements

- **Linux**: NVIDIA GPU with **8 GB+ VRAM**, Post-Ampere (RTX 30xx / 40xx / 50xx or newer), CUDA 12 / 13 compatible driver. For 8 GB GPUs, lower the Find batch size and cap Build parallel multiplicity as shown below.
- **macOS**: Apple Silicon or MPS-capable Mac with **macOS 13.2+** for local inference
- **Python**: 3.12–3.14 ([uv](https://docs.astral.sh/uv/) recommended)

Emap2lig selects the accelerator by platform: Linux uses CUDA, macOS uses MPS.
Other platforms and CPU-only inference are not supported locally.

Model weights and Chemical Component Dictionary (CCD) data download on first run
and are cached in `~/.emap2lig`. Set `EMAP2LIG_HOME` to change the cache location.
See [model weights](docs/models.md).

#### GPU memory guide

Two settings have the largest effect on peak GPU memory:

- **Find**: `--detection-batch-size` controls the sliding-window batch size.
  Lower values use less memory; higher values can improve throughput only when
  enough VRAM is available.
- **Build**: `--multiplicity` is the total number of conformers to generate.
  `--max-parallel-multiplicity` caps how many conformers are generated in one
  forward pass, reducing peak memory without changing the total output count.

<img
  src="https://github.com/kiharalab/Emap2lig/raw/main/assets/gpu-memory-guide.png"
  alt="Emap2lig GPU memory guide for Find detection batch size and Build max parallel multiplicity"
  width="850"
/>

Measured on Linux with an NVIDIA GeForce RTX 5090 32 GB, driver 610.62,
`examples/emd_30556.map.gz`, FP32 precision (not bf16), and `nvidia-smi` peak
sampling. Values vary with map size, ligand size, precision mode, driver, PyTorch/CUDA versions, and other GPU
processes.

| GPU VRAM | Suggested Find `--detection-batch-size` | Suggested Build `--max-parallel-multiplicity` | Notes |
|----------|-----------------------------------------|-----------------------------------------------|-------|
| 8 GB | `4` | `8` | Safer than the default Find batch size on small GPUs. |
| 12 GB | `8` | `8` | Good balance for consumer GPUs with moderate VRAM. |
| 16 GB | `16` | `16` | Fits the measured example with headroom. |
| 24 GB | `16` | `32` | Build `32` is close to 24 GB; reduce to `16` if other processes use VRAM. |
| 32 GB+ | `32` | `32` | Avoid `64` unless you have more than 32 GB free VRAM. |

Example for generating 64 conformers on an 8–12 GB GPU:

```bash
emap2lig \
  --input-map examples/emd_30556.map.gz \
  --output-dir outputs_30556 \
  --ligand-list examples/emd_30556.yaml \
  --emdb-id 30556 \
  --detection-batch-size 4 \
  --multiplicity 64 \
  --max-parallel-multiplicity 8
```

In the benchmark above, Build `multiplicity=64 --max-parallel-multiplicity 8`
used about the same peak memory as `--max-parallel-multiplicity 8` (~6.3 GiB
for the Emap2lig process), while running uncapped with 64 conformers in one pass
used about 31.1 GiB.

#### CLI

```bash
# PyPI (recommended)
pip install emap2lig

# Or with uv
uv tool install emap2lig

emap2lig \
  --input-map examples/emd_30556.map.gz \
  --output-dir outputs_30556 \
  --ligand-list examples/emd_30556.yaml \
  --emdb-id 30556
```

Install from GitHub instead:

```bash
uv tool install --from git+https://github.com/kiharalab/Emap2lig emap2lig
```

`--emdb-id` uses the recommended EMDB contour level. The CLI and Web GUI share a
ligand-list format for CCD, SMILES, and branched ligands, with optional blob
assignments. See the [CLI guide](docs/cli.md), [input formats](docs/input-format.md),
and [installation options](docs/installation.md).

#### Web GUI

Install with the `web` extra (PyPI) or clone the repo. The wheel bundles the frontend;
in a clone, run `uv run python scripts/sync_frontend.py` once to fetch it from npm
(Node.js is not required).

```bash
# PyPI
pip install "emap2lig[web]"
emap2lig-gui

# Clone + uv
git clone https://github.com/kiharalab/Emap2lig.git
cd Emap2lig
uv sync --group web
uv run python scripts/sync_frontend.py
uv run --group web emap2lig-gui
```

Open `http://localhost:40427`. Find and Build show stage-by-stage progress and
support cancelling queued or running jobs. Use Build to inspect and download
selected conformers, or Visualization to reopen an existing output directory
and model individual blobs there. See the [Web GUI guide](docs/web-gui.md).

<img
  src="https://github.com/kiharalab/Emap2lig/raw/main/assets/emap2lig-build.png"
  alt="Emap2lig Web GUI: Emap2lig-Build tab with ligand assignment, results table, and Mol* viewer"
  width="800"
/>

#### Membrane Ligand Classifier

For membrane protein cryo-EM maps, classify detected Find blobs into
`background`, `membrane_lipid_like` (lipids, sterols, detergents), or
`membrane_compound_of_interest` (drugs, cofactors) using a lightweight U-Net
head on top of the frozen Find backbone:

```bash
# Classify blobs in an existing Find output directory
emap2lig-membrane --output-dir outputs_30556

# Or run Find + membrane classification directly from a map
emap2lig-membrane --input-map map.mrc --output-dir outputs_map --emdb-id 30556
```

Results are saved to `membrane/membrane_blobs.csv` and `membrane/membrane_score.mrc`.
See the [Membrane ligand classifier guide](docs/membrane-classifier.md).

#### Python API

Import `InferenceConfig`, `detect_ligand_objects`, and `run_structure_modeling`
from `emap2lig` to run Find and Build from Python. Both stages accept a progress
callback and raise exceptions on failure. See the [API guide](docs/api.md).

#### Agent Skill

```bash
npx skills add kiharalab/Emap2lig --skill emap2lig
```

Then ask your agent: *"Run the Emap2lig pipeline on EMD-30556"*. Guide: [docs/agent-skill.md](docs/agent-skill.md)

## Documentation

| Topic | Guide |
|-------|--------|
| Installation | [docs/installation.md](docs/installation.md) |
| Supported platforms | [docs/platforms.md](docs/platforms.md) |
| CLI | [docs/cli.md](docs/cli.md) |
| Web GUI | [docs/web-gui.md](docs/web-gui.md) |
| KiharaLab web server | [docs/web-server.md](docs/web-server.md) |
| Agent Skill | [docs/agent-skill.md](docs/agent-skill.md) |
| Input formats | [docs/input-format.md](docs/input-format.md) |
| Output structure | [docs/output.md](docs/output.md) |
| Programmatic API | [docs/api.md](docs/api.md) |
| Fragment detection | [docs/fragment-detection.md](docs/fragment-detection.md) |
| Membrane ligand classifier | [docs/membrane-classifier.md](docs/membrane-classifier.md) |
| Model weights | [docs/models.md](docs/models.md) |
| Release process | [docs/release.md](docs/release.md) |

## License

- The **source code** in this repository is released under the [GNU General Public License v3.0](LICENSE).
- The **trained model weights** (including Find, Build, fragment detection, and the membrane ligand classifier) are distributed under a separate license and are **free for academic and non-commercial research use only**.

Commercial use of the model weights is not permitted without permission.
For commercial licensing inquiries, please contact the authors.

See [WEIGHT_LICENSE.md](WEIGHT_LICENSE.md) for full terms.

Weights **download automatically** on first run; see [Model weights](docs/models.md).

## Acknowledgements

Emap2lig builds upon and is inspired by several excellent open-source projects:

- **[Boltz](https://github.com/jwohlwend/boltz)** (Wohlwend et al.) — A
  diffusion-based biomolecular interaction modeling framework. Emap2lig's
  structure prediction approach is inspired by diffusion-based modeling
  techniques pioneered in the Boltz family of models.

- **[Mol\*](https://molstar.org/)** (Sehnal et al.) — An open-source
  molecular visualization library used for 3D rendering of cryo-EM maps and
  predicted ligand structures in the Emap2lig Web GUI.

- **[Hugging Face Hub](https://huggingface.co/KiharaLab/Emap2lig)** — Model
  weight and data distribution platform.

If you use Emap2lig in your research, please cite our work (see below) and
the relevant dependencies above.

## Citation

If you use Emap2lig in your research, please cite the following:

```bibtex
@article{li2026direct,
  title        = {Direct Detection and Atomic Modeling of Ligands in Cryo-EM Maps Using Deep Learning},
  author       = {Li, Shu and Jain, Anika and Kagaya, Yuki and Park, Joon Hong and Kihara, Daisuke},
  journal      = {bioRxiv},
  year         = {2026},
  doi          = {10.64898/2026.06.01.729423},
  url          = {https://www.biorxiv.org/content/10.64898/2026.06.01.729423v1},
  note         = {Preprint}
}
```
