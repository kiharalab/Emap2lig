"""Contract checks for Web inputs and live versus historical outputs."""

import io
import tarfile

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from emap2lig.data.ligand_list import parse_ligand_list
from emap2lig.layout import OutputLayout
from emap2lig.web.app import create_app
from emap2lig.web.ligands import normalize_ligand_specs
from emap2lig.web.results_scan import scan_blobs, scan_results
from emap2lig.web.schemas import LigandSpec
from emap2lig.web.state import create_job


def test_ligand_import_and_modeling_share_cli_semantics(tmp_path):
    source = tmp_path / "ligands.yaml"
    source.write_text("""
- CCD: HEM
  blob_id: 2
- SMILES: CCO
  blobs: [4, 3]
- BRANCHED:
    residues: ["1. NAG", "3. MAN"]
    bonds: [[3, "C1", 1, "O4"]]
  blob_id: [5]
- CCD: NAG
  blob_id: []
""")
    with TestClient(create_app()) as client:
        response = client.post("/api/ligands/parse", json={"text": source.read_text()})
    assert response.status_code == 200, response.text
    specs = [LigandSpec.model_validate(spec) for spec in response.json()]
    records = normalize_ligand_specs(specs)
    assert records == parse_ligand_list(source)
    assert [record.name for record in records] == ["HEM", "LIG1", "LIG2", "NAG"]
    assert [record.blobs for record in records] == [[2], [4, 3], [5], []]
    assert records[2].residues == {1: "NAG", 2: "MAN"}
    assert records[2].bonds == [(2, "C1", 1, "O4")]


def test_ligand_import_rejects_dangling_bond():
    with TestClient(create_app()) as client:
        response = client.post(
            "/api/ligands/parse",
            json={
                "text": '- BRANCHED: {residues: ["1. NAG"], bonds: [[3, C1, 1, O4]]}'
            },
        )
    assert response.status_code == 422
    assert "unknown residue" in response.json()["detail"]


def test_modeling_uses_normalized_records_and_saves_reproducible_yaml(
    tmp_path, monkeypatch
):
    from emap2lig.web.services import _model_sync

    job = create_job(job_type="model", output_dir=tmp_path)
    captured = []

    def fake_model(output_dir, records, cfg, *, blob_ids, on_progress):
        assert output_dir == tmp_path
        assert blob_ids == [5]
        captured.extend(records)
        return OutputLayout(output_dir).build_struct

    monkeypatch.setattr("emap2lig.pipeline.run_structure_modeling", fake_model)
    _model_sync(
        job,
        [
            LigandSpec(
                type="BRANCHED",
                residues={3: "MAN", 1: "NAG"},
                bonds=[(3, "C1", 1, "O4")],
            )
        ],
        [5],
    )
    assert captured[0].bonds == [(2, "C1", 1, "O4")]
    yaml_path = OutputLayout(tmp_path).preprocess / f"ligand_list_{job.id}.yaml"
    assert captured == parse_ligand_list(yaml_path)


def test_live_and_historical_results_serve_same_available_files(tmp_path, monkeypatch):
    monkeypatch.setenv("EMAP2LIG_ALLOWED_ROOTS", str(tmp_path))
    layout = OutputLayout(tmp_path / "run & #1")
    layout.find_blobs.mkdir(parents=True)
    layout.blob(1).touch()
    layout.blob_mask(1).write_bytes(b"blob mask")
    layout.find_maps.mkdir()
    layout.label_mask("backbone").write_bytes(b"segmentation mask")
    layout.label_map("backbone").touch()
    layout.unified_map.parent.mkdir()
    layout.unified_map.write_bytes(b"map")
    blob = layout.build_struct / "blob_1"
    blob.mkdir(parents=True)
    cif = blob / "LIG1 & #1.cif"
    cif.write_bytes(b"cif")
    (blob / "blob_1_results.csv").write_text(
        "conformer_name,consistency_iou\nLIG1 & #1,0.75\nmissing,0.5\n"
    )

    with TestClient(create_app()) as client:
        detect = create_job(job_type="detect", output_dir=layout.root)
        detect.status = "completed"
        detect.blobs = scan_blobs(layout.find_blobs)
        model = create_job(job_type="model", output_dir=layout.root)
        model.status = "completed"
        model.results = scan_results(layout.build_struct)

        historical = client.get("/api/load-results", params={"path": str(layout.root)})
        live = client.get(f"/api/jobs/{model.id}/results")
        assert historical.status_code == live.status_code == 200
        assert client.get(historical.json()["unified_map_path"]).content == b"map"
        for result in (historical, live):
            [conformer] = result.json()["results"][0]["conformers"]
            assert conformer["mask_url"] is None
            assert client.get(conformer["cif_url"]).content == b"cif"
            archive = client.post(
                "/api/download-archive", json={"urls": [conformer["cif_url"]]}
            )
            assert archive.status_code == 200, archive.text
            with tarfile.open(
                fileobj=io.BytesIO(archive.content), mode="r:gz"
            ) as bundle:
                assert bundle.getnames() == [cif.name]

        live_blobs = client.get(f"/api/jobs/{detect.id}/blobs").json()["blobs"]
        for [blob_info] in (historical.json()["blobs"], live_blobs):
            assert blob_info["id"] == 1
            assert client.get(blob_info["mask_url"]).content == b"blob mask"

        [mask] = client.get(f"/api/jobs/{detect.id}/segmentation-maps").json()
        assert mask["label"] == "backbone"
        assert client.get(mask["url"]).content == b"segmentation mask"
