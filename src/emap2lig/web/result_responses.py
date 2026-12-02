"""HTTP representations of output files shared by live and historical results."""

from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote, urlencode

from .schemas import BlobInfoResponse, BlobResultResponse, ConformerResponse
from .state import BlobInfo, BlobResult


def job_file_url(job_id: str, relative_path: str) -> str:
    return f"/api/files/{quote(job_id, safe='')}/{quote(relative_path)}"


def server_file_url(path: Path) -> str:
    return "/api/serve-path?" + urlencode({"path": str(path)})


def blob_responses(
    blobs: list[BlobInfo], file_url: Callable[[str], str]
) -> list[BlobInfoResponse]:
    return [
        BlobInfoResponse(
            id=blob.id,
            num_voxels=blob.num_voxels,
            mask_url=file_url(blob.mask_path),
            density_url=file_url(blob.density_path),
        )
        for blob in blobs
    ]


def result_responses(
    results: list[BlobResult], file_url: Callable[[str], str]
) -> list[BlobResultResponse]:
    return [
        BlobResultResponse(
            blob_id=result.blob_id,
            conformers=[
                ConformerResponse(
                    name=conformer.name,
                    score=conformer.score,
                    cif_url=file_url(conformer.cif_path),
                    mask_url=file_url(conformer.mask_path)
                    if conformer.mask_path
                    else None,
                )
                for conformer in result.conformers
            ],
        )
        for result in results
    ]
