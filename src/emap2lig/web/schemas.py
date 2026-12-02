"""Pydantic request / response models for the REST API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .state import JobStatus, JobType, StageStatus


# ---------------------------------------------------------------------------
# Ligand specification (frontend → backend)
# ---------------------------------------------------------------------------


class LigandSpec(BaseModel):
    type: Literal["CCD", "SMILES", "BRANCHED"]
    name: str | None = None
    smiles: str | None = None
    residues: dict[int, str] | None = None
    bonds: list[tuple[int, str, int, str]] | None = None
    blob_id: list[int] | None = None


# ---------------------------------------------------------------------------
# Job responses
# ---------------------------------------------------------------------------


class BlobInfoResponse(BaseModel):
    id: int
    num_voxels: int
    mask_url: str
    density_url: str


class ConformerResponse(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    name: str
    score: float
    cif_url: str
    mask_url: str | None = None


class BlobResultResponse(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    blob_id: int
    conformers: list[ConformerResponse] = Field(default_factory=list)


class StageProgressResponse(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    stage: str
    status: StageStatus
    current: int
    total: int | None = None
    failed: int = 0
    message: str = ""
    started_at: datetime | None = None
    finished_at: datetime | None = None


class JobResponse(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    id: str
    type: JobType
    status: JobStatus
    created_at: datetime
    progress: str
    stages: list[StageProgressResponse] = Field(default_factory=list)
    error: str | None = None
    output_dir: str | None = None
    num_blobs: int | None = None
    detect_job_id: str | None = None
    unified_map_url: str | None = None
    queue_position: int | None = None
    cancel_requested: bool = False
    started_at: datetime | None = None
    finished_at: datetime | None = None


class JobSummaryResponse(BaseModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    id: str
    type: JobType
    status: JobStatus
    created_at: datetime
    output_dir: str | None = None
    detect_job_id: str | None = None
    queue_position: int | None = None


class JobCreateResponse(BaseModel):
    job_id: str


class BlobListResponse(BaseModel):
    blobs: list[BlobInfoResponse]


class ResultsResponse(BaseModel):
    results: list[BlobResultResponse]


class LoadResultsResponse(BlobListResponse, ResultsResponse):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    unified_map_path: str | None = None


class SegmentationMapResponse(BaseModel):
    label: str
    filename: str
    url: str


# ---------------------------------------------------------------------------
# Model / cache info
# ---------------------------------------------------------------------------


class ModelStatusResponse(BaseModel):
    detection_model: bool  # True if cached
    structure_model: bool


class ModelWeightInfo(BaseModel):
    key: str
    filename: str
    path: str
    exists: bool
    size_mb: float | None = None  # file size in MB, None if not exists


class DownloadFileInfo(BaseModel):
    key: str
    filename: str
    cached: bool
    size_bytes: int | None = None  # from HF Hub metadata
    downloaded_bytes: int | None = None  # bytes on disk (cached file or .incomplete)


class DownloadStatusResponse(BaseModel):
    downloading: bool
    error: str | None = None
    files: list[DownloadFileInfo]
    total_bytes: int | None = None
    downloaded_bytes: int | None = None


class CacheInfoResponse(BaseModel):
    cache_dir: str
    models: list[ModelWeightInfo]


class SetCacheDirRequest(BaseModel):
    cache_dir: str


# ---------------------------------------------------------------------------
# GPU info
# ---------------------------------------------------------------------------


class GpuInfo(BaseModel):
    id: int
    name: str
    memory_mb: int


class GpuListResponse(BaseModel):
    cuda_available: bool
    mps_available: bool = False
    accelerator: Literal["cuda", "mps"] | None = None
    gpus: list[GpuInfo]
