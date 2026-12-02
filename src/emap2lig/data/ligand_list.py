"""Ligand list files: YAML (or one-line plain text) ↔ :class:`LigandRecord`.

Supported entries::

    - CCD: HEM                      # or the string form "CCD:HEM"
    - SMILES: CC(=O)O               # or "SMILES:CC(=O)O"
    - BRANCHED:
        residues: ["1. NAG", "2. NAG"]
        bonds: [[2, "C1", 1, "O4"]]
      blob_id: [1, 2]               # optional, on any entry (alias: blobs)

CCD records are named by their code; SMILES and BRANCHED records are named
``LIG1``, ``LIG2``, ... in file order.
"""

import itertools
import logging
from collections.abc import Iterator
from pathlib import Path

import yaml

from .types import LigandRecord

logger = logging.getLogger(__name__)

_STRING_PREFIXES = ("CCD", "SMILES")


def parse_ligand_list(path: Path | str) -> list[LigandRecord]:
    """Parse a ligand list file; unrecognized entries are skipped with a warning."""
    return parse_ligand_text(Path(path).read_text(), source=str(path))


def parse_ligand_text(
    content: str, *, source: str = "ligand list"
) -> list[LigandRecord]:
    """Read a ligand list from text using the same rules as the CLI."""
    content = content.strip()
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError:
        logger.info(f"YAML parsing failed, trying plain text format for {source}")
        return _parse_plain_text(content, source)

    items = data if isinstance(data, list) else ([] if data is None else [data])
    return normalize_ligand_entries(items)


def normalize_ligand_entries(items: list[object]) -> list[LigandRecord]:
    """Normalize YAML-shaped entries and assign stable names in input order."""
    names = (f"LIG{i}" for i in itertools.count(1))
    records = []
    for item in items:
        record = _parse_entry(item, names)
        if record is None:
            logger.warning(f"Unrecognized ligand entry: {item}")
        else:
            records.append(record)
    return records


def write_ligand_list(records: list[LigandRecord], path: Path | str) -> Path:
    """Write *records* as a YAML ligand list readable by :func:`parse_ligand_list`."""
    items = [_record_to_entry(record) for record in records]
    path = Path(path)
    with open(path, "w") as f:
        yaml.safe_dump(items, f, sort_keys=False)
    return path


def _parse_plain_text(content: str, path: Path | str) -> list[LigandRecord]:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if len(lines) == 1:
        record = _parse_entry(lines[0], (f"LIG{i}" for i in itertools.count(1)))
        if record is not None:
            return [record]
    logger.error(
        f"Unsupported file format for {path}. Supported formats: YAML files with "
        "lists/single items, or plain text with a single CCD:/SMILES: entry."
    )
    return []


def _parse_entry(item: object, names: Iterator[str]) -> LigandRecord | None:
    if isinstance(item, str):
        key, sep, value = item.partition(":")
        key = key.strip().upper()
        if not sep or key not in _STRING_PREFIXES:
            return None
        item = {key: value.strip()}
    if not isinstance(item, dict):
        return None

    blobs = item.get("blob_id", item.get("blobs"))
    if blobs is not None:
        values = blobs if isinstance(blobs, list) else [blobs]
        blobs = list(dict.fromkeys(int(blob) for blob in values))

    if "BRANCHED" in item:
        branched = item["BRANCHED"]
        if not isinstance(branched, dict):
            return None
        residues, ids = _normalize_residues(branched.get("residues") or [])
        if not residues:
            return None
        bonds = []
        for left, atom1, right, atom2 in branched.get("bonds") or []:
            if int(left) not in ids or int(right) not in ids:
                raise ValueError(f"Bond refers to an unknown residue: {left}, {right}")
            if not all(
                isinstance(atom, str) and atom.strip() for atom in (atom1, atom2)
            ):
                raise ValueError("Bond atom names must be nonempty")
            bonds.append(
                (ids[int(left)], atom1.strip(), ids[int(right)], atom2.strip())
            )
        return LigandRecord(
            type="BRANCHED",
            name=next(names),
            blobs=blobs,
            residues=residues,
            bonds=bonds,
        )
    if "CCD" in item:
        name = str(item["CCD"] or "").strip().upper()
        return LigandRecord(type="CCD", name=name, blobs=blobs) if name else None
    if "SMILES" in item:
        smiles = str(item["SMILES"] or "").strip()
        if smiles:
            return LigandRecord(
                type="SMILES", name=next(names), blobs=blobs, smiles=smiles
            )
    return None


def _normalize_residues(
    entries: list[str] | dict[int, str],
) -> tuple[dict[int, str], dict[int, int]]:
    """Map input residue IDs to the contiguous indices used by the pipeline."""
    if isinstance(entries, dict):
        pairs = entries.items()
    elif isinstance(entries, list):
        rows = (entry.partition(".") for entry in entries if isinstance(entry, str))
        pairs = ((key, code) for key, sep, code in rows if sep)
    else:
        raise ValueError("BRANCHED residues must be a list or mapping")
    residues: dict[int, str] = {}
    ids: dict[int, int] = {}
    for key, code in pairs:
        key = int(key)
        if not isinstance(code, str):
            raise ValueError(f"Invalid CCD code for residue {key}")
        code = code.strip().upper()
        if not code:
            continue
        if key in ids:
            raise ValueError(f"Duplicate residue ID: {key}")
        index = len(residues) + 1
        ids[key] = index
        residues[index] = code
    return residues, ids


def _record_to_entry(record: LigandRecord) -> dict:
    if record.type == "CCD":
        entry: dict = {"CCD": record.name}
    elif record.type == "SMILES":
        entry = {"SMILES": record.smiles}
    else:
        residues = sorted((record.residues or {}).items())
        branched: dict = {"residues": [f"{idx}. {name}" for idx, name in residues]}
        if record.bonds:
            branched["bonds"] = [list(bond) for bond in record.bonds]
        entry = {"BRANCHED": branched}
    if record.blobs is not None:
        entry["blob_id"] = list(record.blobs)
    return entry
