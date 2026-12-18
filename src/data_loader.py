"""Automated, verifiable ingestion of the Kaggle ``williamdennis/de-lu-electricity-market`` dataset.

Resolution order:
1. A local copy already present in ``data/raw/`` (parquet preferred over CSV);
2. ``kagglehub.dataset_download`` (copied into ``data/raw/``);
3. Direct HTTPS download from the public Kaggle API v1 zip endpoint.

The loaded frame is validated against its structural contract (76 columns, hourly UTC grid).
"""
from __future__ import annotations

import io
import logging
import shutil
import zipfile
from pathlib import Path

import pandas as pd

from src.config import KAGGLE_DATASET_SLUG, RAW_DIR

LOGGER = logging.getLogger(__name__)
KAGGLE_V1_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET_SLUG}"
EXPECTED_N_COLUMNS = 76
EXPECTED_MIN_ROWS = 61_369
RAW_STEM = "dataset_de_lu"


def _local_candidates(raw_dir: Path) -> list[Path]:
    return [raw_dir / f"{RAW_STEM}.parquet", raw_dir / f"{RAW_STEM}.csv"]


def _download_with_kagglehub(raw_dir: Path) -> bool:
    try:
        import kagglehub

        cache_path = Path(kagglehub.dataset_download(KAGGLE_DATASET_SLUG))
    except Exception as exc:  # network, auth or package issues -> fall back to HTTPS
        LOGGER.warning("kagglehub download failed (%s); falling back to HTTPS.", type(exc).__name__)
        return False
    copied = False
    for src in cache_path.rglob(f"{RAW_STEM}.*"):
        if src.suffix in {".parquet", ".csv"}:
            shutil.copy2(src, raw_dir / src.name)
            copied = True
    return copied


def _download_with_https(raw_dir: Path) -> bool:
    import requests

    resp = requests.get(KAGGLE_V1_URL, timeout=300)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        members = [m for m in zf.namelist() if Path(m).name.startswith(RAW_STEM)]
        for m in members:
            target = raw_dir / Path(m).name
            with zf.open(m) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    return bool(members)


def ensure_raw_dataset(raw_dir: Path = RAW_DIR) -> Path:
    """Return the path of the raw dataset file, downloading it if necessary."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for cand in _local_candidates(raw_dir):
        if cand.exists():
            return cand
    # A previously downloaded archive may already exist.
    for archive in raw_dir.glob("*.zip"):
        with zipfile.ZipFile(archive) as zf:
            for m in zf.namelist():
                if Path(m).name.startswith(RAW_STEM):
                    zf.extract(m, raw_dir)
        for cand in _local_candidates(raw_dir):
            if cand.exists():
                return cand
    if not _download_with_kagglehub(raw_dir):
        _download_with_https(raw_dir)
    for cand in _local_candidates(raw_dir):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Could not obtain {KAGGLE_DATASET_SLUG} into data/raw/")


def load_raw_dataset(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load the raw Kaggle frame (61,369 x 76) and assert its structural contract."""
    path = ensure_raw_dataset(raw_dir)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    if "timestamp_utc" not in df.columns and df.index.name == "timestamp_utc":
        df = df.reset_index()
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    assert df.shape[1] == EXPECTED_N_COLUMNS, f"expected 76 columns, got {df.shape[1]}"
    assert len(df) >= EXPECTED_MIN_ROWS, f"expected >= {EXPECTED_MIN_ROWS} rows, got {len(df)}"
    assert not df["timestamp_utc"].duplicated().any(), "duplicate UTC timestamps in raw data"
    return df.reset_index(drop=True)
