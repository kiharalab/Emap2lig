"""Translate between HTTP ligand specs and the pipeline's ligand entries."""

from ..data.ligand_list import normalize_ligand_entries, parse_ligand_text
from ..data.types import LigandRecord
from .schemas import LigandSpec


def normalize_ligand_specs(specs: list[LigandSpec]) -> list[LigandRecord]:
    entries: list[object] = []
    for spec in specs:
        if spec.type == "BRANCHED":
            value = {
                "residues": dict(sorted((spec.residues or {}).items())),
                "bonds": spec.bonds,
            }
        elif spec.type == "SMILES":
            value = spec.smiles
        else:
            value = spec.name
        entries.append({spec.type: value, "blob_id": spec.blob_id})
    return normalize_ligand_entries(entries)


def parse_ligand_specs(text: str) -> list[LigandSpec]:
    return [
        LigandSpec(
            type=record.type,
            name=record.name if record.type == "CCD" else None,
            smiles=record.smiles,
            residues=record.residues,
            bonds=record.bonds,
            blob_id=record.blobs,
        )
        for record in parse_ligand_text(text)
    ]
