"""Stage 2 — structure modeling and ligand import endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ..ligands import parse_ligand_specs
from ..schemas import JobCreateResponse, LigandSpec
from ..services import _ensure_jobs_root, run_modeling, validate_gpu_selection
from ..state import Job, create_job, get_job

router = APIRouter(prefix="/api", tags=["model"])


class ModelingOptions(BaseModel):
    ligand_list: list[LigandSpec]
    gpu: list[int] | int = 0
    multiplicity: int = 1
    max_parallel_multiplicity: int = 8
    num_sampling_steps: int | None = Field(default=None, ge=1)


class ModelRequest(ModelingOptions):
    job_id: str


class BlobModelRequest(ModelingOptions):
    detect_job_id: str | None = None
    output_dir: str | None = None
    blob_ids: list[int]


class LigandImportRequest(BaseModel):
    text: str


@router.post(
    "/ligands/parse", response_model=list[LigandSpec], response_model_exclude_none=True
)
async def import_ligand_list(body: LigandImportRequest):
    """Parse uploaded or server-side ligand-list text with the CLI parser."""
    try:
        return parse_ligand_specs(body.text)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc


def _completed_detection(job_id: str) -> Job:
    job = get_job(job_id)
    if job is None:
        raise HTTPException(404, f"Job {job_id} not found")
    if job.type != "detect" or job.status != "completed":
        raise HTTPException(
            400,
            f"Detection job {job_id} is not completed (status={job.status})",
        )
    return job


def _submit_modeling(
    request: Request,
    body: ModelingOptions,
    output_dir: Path,
    *,
    detection: Job | None = None,
    blob_ids: list[int] | None = None,
) -> JobCreateResponse:
    _ensure_jobs_root()
    gpu_list = body.gpu if isinstance(body.gpu, list) else [body.gpu]
    try:
        validate_gpu_selection(gpu_list)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    job = create_job(
        job_type="model",
        output_dir=output_dir,
        gpu=gpu_list,
        multiplicity=body.multiplicity,
        max_parallel_multiplicity=body.max_parallel_multiplicity,
        num_sampling_steps=body.num_sampling_steps,
        detect_job_id=detection.id if detection else None,
    )
    if detection is not None:
        job.blobs = detection.blobs
        job.num_blobs = detection.num_blobs

    request.app.state.runner.submit(
        job, lambda: run_modeling(job, body.ligand_list, blob_ids)
    )
    return JobCreateResponse(job_id=job.id)


@router.post("/model", response_model=JobCreateResponse)
async def start_modeling(body: ModelRequest, request: Request):
    """Start structure modeling on previously detected blobs (Stage 2)."""
    detection = _completed_detection(body.job_id)
    return _submit_modeling(request, body, detection.output_dir, detection=detection)


@router.post("/model-blob", response_model=JobCreateResponse)
async def start_blob_modeling(body: BlobModelRequest, request: Request):
    """Run incremental modeling on selected blobs in a job or output directory."""
    if not body.blob_ids:
        raise HTTPException(400, "blob_ids must contain at least one blob ID")
    if body.detect_job_id:
        detection = _completed_detection(body.detect_job_id)
        return _submit_modeling(
            request,
            body,
            detection.output_dir,
            detection=detection,
            blob_ids=body.blob_ids,
        )
    if not body.output_dir:
        raise HTTPException(400, "Either detect_job_id or output_dir must be provided")
    output_dir = Path(body.output_dir).expanduser().resolve()
    if not output_dir.is_dir():
        raise HTTPException(404, f"Directory not found: {body.output_dir}")
    return _submit_modeling(request, body, output_dir, blob_ids=body.blob_ids)
