"""Transformation des observations Landsat, sans utiliser la cible dans les variables."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CITIES = {"Madrid": "madrid_train.parquet", "Amsterdam": "amsterdam_data.parquet"}
EVENTS = {"Madrid": 1960, "Amsterdam": 1945}
KEY = ["px_key", "py_key"]
BANDS = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
INDICES = ["NDVI", "NDBI", "MNDWI", "BSI"]
SIGNALS = BANDS + INDICES
SLOTS = [f"{b}_{i}" for i in (1, 2, 3) for b in BANDS + ["qa_valid"]]
PERIODS = [(1984, 1993), (1994, 2003), (2004, 2013), (2014, 2025)]
BASE = ["avg_" + b for b in BANDS]


def classes(years, city):
    values = np.asarray(years, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Cible manquante ou non finie")
    return 1 + np.searchsorted([EVENTS[city], 1984, 2004], values, side="left")


def spectral(batch):
    """Garder le premier créneau complet par année, sans mélanger les acquisitions."""
    result = np.full((len(batch), len(SIGNALS)), np.nan, dtype=np.float32)
    for slot in (1, 2, 3):
        bands = batch[[f"{b}_{slot}" for b in BANDS]].to_numpy(dtype=np.float32, na_value=np.nan)
        valid = batch[f"qa_valid_{slot}"].eq(True).fillna(False).to_numpy(dtype=bool)
        use = np.isnan(result[:, 0]) & valid & np.isfinite(bands).all(1) & (bands[:, 0] <= 15000)
        b, g, r, n, s, _ = bands[use].T

        def ratio(x, y):
            return np.divide(x - y, x + y, out=np.full_like(x, np.nan), where=(x + y) != 0)

        result[use] = np.column_stack(
            [bands[use], ratio(n, r), ratio(s, n), ratio(g, s), ratio(s + r, n + b)]
        )
    return result


def aggregate(metadata, annual, city, labels):
    if len(metadata) != len(annual) or metadata[KEY + ["year"]].isna().any().any():
        raise ValueError("Clés temporelles incomplètes")
    if not metadata.city.eq(city).all() or not metadata.year.between(1984, 2025).all():
        raise ValueError("Ville ou période hors périmètre")
    if metadata.duplicated(KEY + ["year"]).any():
        raise ValueError("Doublon pixel-année")
    groups = metadata.groupby(KEY, sort=True)
    keys = groups.size().index.to_frame(index=False)
    ids = groups.ngroup().to_numpy()
    yearly = pd.DataFrame(annual, columns=SIGNALS)
    by_pixel = yearly.groupby(ids)
    parts = [keys, by_pixel.mean().add_prefix("avg_"), by_pixel.std().add_prefix("sd_")]
    periods = []
    for first, last in PERIODS:
        selected = metadata.year.between(first, last).to_numpy()
        avg = yearly.loc[selected].groupby(ids[selected]).mean().reindex(keys.index)
        periods.append(avg)
        parts.append(avg.add_prefix(f"from{first}_"))
    parts.append((periods[-1] - periods[0]).add_prefix("shift_"))
    frame = pd.concat(parts, axis=1)
    if labels:
        if groups.weighted_mean_year.nunique(dropna=False).ne(1).any():
            raise ValueError("Plusieurs cibles pour un pixel")
        frame["age_class"] = classes(groups.weighted_mean_year.first(), city)
    valid = frame.avg_Blue.notna()
    audit = {
        "rows": len(metadata),
        "pixels": len(frame),
        "years": [int(metadata.year.min()), int(metadata.year.max())],
        "valid_rows": int(yearly.Blue.count()),
        "excluded_pixels": int((~valid).sum()),
    }
    return frame.loc[valid].reset_index(drop=True), audit


def transform(path: Path, city: str, *, labels: bool = False):
    file = pq.ParquetFile(path)
    cols = KEY + ["year", "city"] + (["weighted_mean_year"] if labels else [])
    missing = set(cols + SLOTS) - set(file.schema_arrow.names)
    if missing or not file.metadata.num_rows:
        raise ValueError(f"Source vide ou colonnes manquantes {sorted(missing)}")
    meta = file.read(columns=cols).to_pandas()
    matrix = np.empty((len(meta), len(SIGNALS)), dtype=np.float32)
    offset = 0
    for batch in file.iter_batches(batch_size=125000, columns=SLOTS):
        matrix[offset : offset + len(batch)] = spectral(batch.to_pandas())
        offset += len(batch)
    return aggregate(meta, matrix, city, labels)


def prepare():
    import json

    folder = Path("data/processed")
    folder.mkdir(parents=True, exist_ok=True)
    audit = {}
    for city, name in CITIES.items():
        frame, info = transform(Path("data/raw") / name, city, labels=True)
        frame.to_parquet(folder / f"{city}.parquet", index=False)
        info["counts"] = [int((frame.age_class == j).sum()) for j in range(1, 5)]
        audit[city] = info
        print(city, info, flush=True)
    (folder / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
