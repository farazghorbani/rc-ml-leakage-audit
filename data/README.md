# Raw Third-Party Laboratory Archives

Raw third-party geotechnical datasets are **excluded from version control** (see root `.gitignore`) to keep repository history lightweight and respect upstream source distribution terms.

Place the unmodified files at the exact relative paths below before executing `scripts/run_phase1_audit.py`–`scripts/run_phase3_audit.py` or `pytest`.

## Required Files & Expected SHA-256 Checksums

| Dataset Key | Expected Path | Size (Bytes) | SHA-256 Digest | Public Source |
| --- | --- | ---: | --- | --- |
| `facciorusso_csv` | `data/facciorusso/italian_clays_cleaned.csv` | `369,423` | `f717fef72b2c9b64472563627673449e3bc212634427ce56c81bcded2622f05c` | Facciorusso (2020/2021) Italian Clays RC/CTS archive — Zenodo record `3600964` (`https://zenodo.org/records/3600964`) |
| `facciorusso_xlsx` | `data/facciorusso/Italian_Clays_Archive.xlsx` | `49,985,170` | `df9402610d3fba7f03ec8f50b19e625e1df468076f76a90fc4755a4bf94024d4` | Facciorusso (2020/2021) original Excel workbook — Zenodo record `3600964` (`https://zenodo.org/records/3600964`) |
| `ciancimino_mat` | `data/ciancimino/Database_Cianciminoetal2022.mat` | `141,706` | `a9a351dca206f778449aba134c1a15a906bd4a783648976794cb4819de08dd24` | Ciancimino et al. (2023), *Bulletin of Earthquake Engineering* (`BEE`) supplementary `.mat` archive |
| `gaudiosi_zip` | `data/gaudiosi/MS_STUDIES_G_G0_AND_D_CURVES_WITH_EG-UNIT_ver3.zip` | `619,490` | `2f6412963345ac7a59f13e60b65c83426e31190e173f766444992250e415a278` | Gaudiosi et al. (2023), *Scientific Data* / Zenodo `ver3` archive (`MS_STUDIES_G_G0_AND_D_CURVES_WITH_EG-UNIT_ver3.zip`) |

## Archive Summary & Integrity Verification

1. **Facciorusso (2020/2021):** `164` cohesive soil specimens from `55` Italian sites (`2,863` strain-$G/G_{\max}$ points; `2,673` measured + `190` plateau-backfilled $D$ points; threshold strains $\gamma_l$, $\gamma_v$ available on `132` complete specimens).
2. **Ciancimino et al. (2023):** `252` specimens (`110` PoliTO Resonant Column including `104` fine-grained RC curves + `142` UniRoma1 CDSDSS including `127` fine-grained curves; `55` paired specimens with both $G_{0,\mathrm{field}}$ and $G_{0,\mathrm{lab}}$).
3. **Gaudiosi et al. (2023):** `485` seismic microzonation curves (`metadata_file_ver3.xlsx` + raw CSVs inside the ZIP), including `52` curves overlapping Facciorusso/Ciancimino (`275` deduplicated fine-grained external test curves).

Verify hashes against [`results/raw_data_hashes.csv`](../results/raw_data_hashes.csv) after placing files:

```bash
python -c "import pandas as pd; from rc_audit.config import collect_raw_file_hashes; print(pd.DataFrame(collect_raw_file_hashes())[['dataset_key','size_bytes','sha256']].to_string(index=False))"
pytest tests/test_data_loaders.py -v
```
