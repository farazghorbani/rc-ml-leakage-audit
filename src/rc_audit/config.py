"""Repository configuration, deterministic seed, paths, and raw data SHA-256 hashing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

RANDOM_SEED: int = 42
PATM_KPA: float = 101.325
DARENDELI_DEFAULT_FREQ_HZ: float = 1.0
DARENDELI_DEFAULT_N_CYCLES: int = 10
CDSDSS_K0: float = 0.5

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = REPO_ROOT / "data"
RESULTS_DIR: Path = REPO_ROOT / "results"

FACCIORUSSO_CSV: Path = DATA_DIR / "facciorusso" / "italian_clays_cleaned.csv"
FACCIORUSSO_XLSX: Path = DATA_DIR / "facciorusso" / "Italian_Clays_Archive.xlsx"
CIANCIMINO_MAT: Path = DATA_DIR / "ciancimino" / "Database_Cianciminoetal2022.mat"
GAUDIOSI_ZIP: Path = (
    DATA_DIR / "gaudiosi" / "MS_STUDIES_G_G0_AND_D_CURVES_WITH_EG-UNIT_ver3.zip"
)

RAW_DATASETS: dict[str, Path] = {
    "facciorusso_csv": FACCIORUSSO_CSV,
    "facciorusso_xlsx": FACCIORUSSO_XLSX,
    "ciancimino_mat": CIANCIMINO_MAT,
    "gaudiosi_zip": GAUDIOSI_ZIP,
}


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_raw_file_hashes() -> list[dict[str, Any]]:
    """Collect file sizes and SHA-256 hashes for all raw dataset files."""
    records: list[dict[str, Any]] = []
    for key, path in RAW_DATASETS.items():
        if not path.exists():
            raise FileNotFoundError(f"Required raw dataset missing: {path}")
        records.append(
            {
                "dataset_key": key,
                "filename": path.name,
                "relative_path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "size_bytes": path.stat().st_size,
                "sha256": compute_sha256(path),
            }
        )
    return records
