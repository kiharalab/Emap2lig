# Input Formats

## Cryo-EM map

CLI flag: `--input-map`

| Format | Notes |
|--------|--------|
| `.mrc` | Standard MRC2014; orthogonal cell (90° angles) |
| `.map.gz` | Gzip-compressed map |

The pipeline reads the map via `mrcfile`, then:

1. **Resamples** to **1.0 Å/voxel** (`preprocess/unified.mrc`)
2. **Normalizes** using a contour level (see [Map normalization](#map-normalization))
3. **Crops** to density content for detection

Non-orthogonal maps are rejected at read time.

Web GUI and [KiharaLab web server](web-server.md) accept the same map types through
their upload interfaces.

## Ligand list (YAML)

CLI flag: `--ligand-list`

The CLI and Web GUI read the same YAML ligand list. Each item is a **CCD**,
**SMILES**, or **BRANCHED** ligand. CCD entries use the component code as their
name. SMILES and BRANCHED entries share a sequence of names (`LIG1`, `LIG2`,
and so on) in input order.

### CCD ligands

```yaml
- CCD: ATP
```

Uses the Chemical Component Dictionary (reference conformers from HuggingFace).

### SMILES ligands

```yaml
- SMILES: CCO
```

RDKit builds 3D coordinates from the SMILES string.

### Branched ligands

```yaml
- BRANCHED:
    residues:
      - "1. NAG"
      - "2. NAG"
    bonds:
      - [1, "C1", 2, "O4"]
```

- `residues` lists entries in `"index. CCD-code"` format with unique residue IDs.
- `bonds` lists `[res1_idx, atom1, res2_idx, atom2]` entries. Each endpoint refers to a residue ID in the list and has a nonempty atom name.

### Example files

Simple (`examples/emd_30556.yaml`):

```yaml
- CCD: HEM
- CCD: FAD
- CCD: NDP
- CCD: NAG
```

Branched (`examples/emd_7783.yaml`):

```yaml
- BRANCHED:
    residues:
      - 1. NAG
      - 2. NAG
    bonds:
      - [2, "C1", 1, "O4"]
- CCD: NAG
- CCD: CO3
```

### Optional blob assignment

After Find, restrict which blobs each ligand uses:

```yaml
- CCD: ATP
  blob_id: 1

- SMILES: CCO
  blob_id: [2, 3]

- BRANCHED:
    residues:
      - "1. NAG"
      - "2. NAG"
    bonds:
      - [1, "C1", 2, "O4"]
  blob_id: [4, 5, 6]
```

`blob_id` accepts a single integer or a list and has the alias `blobs`. Omit
it to consider all detected blobs for that ligand. An empty list assigns the
ligand to zero blobs. The Web GUI preserves these assignments when importing YAML.

## Map normalization

Contour level controls density scaling before detection. Provide **one** of:

| CLI flag | Behavior |
|----------|----------|
| `--emdb-id` | Fetch recommended contour level from EMDB (e.g. `30556`) |
| `--contour-level` | Use a numeric level directly |

If neither is set, the pipeline still resamples to 1.0 Å/voxel but uses default
normalization without an EMDB contour.

Web GUI exposes the same choices in the Find run options panel.
