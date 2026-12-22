"""``emap2lig-membrane``: classify Find ligand blobs in membrane cryo-EM maps."""

from collections import Counter
import logging
from pathlib import Path

import typer

from ..utils.log import setup_logging
from .common import DEFAULTS, make_config, make_tqdm_callback, run_stage

logger = logging.getLogger("emap2lig.cli.membrane")

app = typer.Typer()


@app.command()
def main(
    output_dir: Path = typer.Option(
        Path("./output"),
        "--output-dir",
        help="Pipeline output directory (reuses existing Find outputs if present)",
    ),
    input_map: Path | None = typer.Option(
        None,
        "--input-map",
        help="Path to input cryo-EM map (required if Find has not run in --output-dir)",
    ),
    gpu: int = typer.Option(DEFAULTS.gpu, "--gpu", help="Accelerator device ID"),
    emdb_id: str | None = typer.Option(
        None, "--emdb-id", help="EMDB ID for contour level lookup when running Find"
    ),
    contour_level: float | None = typer.Option(
        None, "--contour-level", help="Contour level (default: from EMDB or the map)"
    ),
    detection_batch_size: int = typer.Option(
        DEFAULTS.detection_batch_size,
        "--detection-batch-size",
        min=1,
        help="Batch size for sliding-window Find and membrane blob scoring",
    ),
) -> None:
    """Classify Find ligand blobs as background, lipid-like, or compound of interest."""
    setup_logging()
    cfg = make_config(
        gpu=gpu, contour_level=contour_level, detection_batch_size=detection_batch_size
    )

    from ..pipeline import classify_membrane_blobs

    results = run_stage(
        classify_membrane_blobs,
        output_dir,
        cfg,
        input_map=input_map,
        emdb_id=emdb_id,
        on_progress=make_tqdm_callback(),
    )
    counts = Counter(row.pred_class for row in results)
    summary = ", ".join(f"{cls}={n}" for cls, n in sorted(counts.items()))
    logger.info(f"Membrane classification complete ({len(results)} blobs: {summary})")


if __name__ == "__main__":
    app()
