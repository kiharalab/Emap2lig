# Installation

Emap2lig supports **Python 3.12–3.14** and uses **uv** for dependency management.

## Option A: CLI only (`uv tool install` or PyPI)

Install `emap2lig` and `fragment-detect` on your PATH without cloning the
repository:

```bash
uv tool install --from git+https://github.com/kiharalab/Emap2lig emap2lig
```

Or from PyPI:

```bash
pip install emap2lig
# or
uv tool install emap2lig
```

Verify:

```bash
emap2lig --help
fragment-detect --help
```

If you installed with `uv tool install emap2lig` from PyPI, update with:

```bash
uv tool upgrade emap2lig
```

This path does **not** include the Web GUI (see Option B or C).

## Option B: Clone the repository

Use this for development, `uv run` workflows, or the Web GUI:

```bash
git clone https://github.com/kiharalab/Emap2lig.git
cd Emap2lig
uv sync
```

Run CLI commands from the repo:

```bash
uv run emap2lig --help
uv run fragment-detect --help
```

### Web GUI dependencies

The GUI needs the `web` dependency group and the web UI bundle. The bundle is not
tracked in git; fetch it from npm once (**Node.js is not required**):

```bash
uv run python scripts/sync_frontend.py
uv sync --group web
uv run --group web emap2lig-gui
```

See [Web GUI](web-gui.md) for ports, headless mode, and frontend development.

## Option C: PyPI with Web GUI

The `web` extra installs the GUI dependencies. PyPI distributions include the
prebuilt Web UI, so you can launch the GUI after installation.

```bash
pip install "emap2lig[web]"
emap2lig-gui
```

## Model weights

Weights and CCD data download automatically on first run to `~/.emap2lig/`
(`models/` and `ccd/`). Set `EMAP2LIG_HOME` to use a different directory.
See [Model weights](models.md) for files, licensing, and maintainer update steps.

## Hardware (local only)

Local inference requires one of the supported accelerator platforms:

| Platform | Accelerator | Notes |
|----------|-------------|-------|
| Linux | NVIDIA CUDA GPU | CUDA 12/13 compatible driver; 8 GB+ VRAM recommended |
| macOS | Apple MPS | macOS 13.2+ required for MPS Conv3d inference |

CPU inference and other platforms are not supported locally. See
[Supported platforms](platforms.md) and [README — Local usage](../README.md#local).
