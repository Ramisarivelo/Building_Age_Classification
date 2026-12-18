"""Modèle source et évaluation géographique. Les labels d'Amsterdam restent locaux."""

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from .features import BASE, EVENTS, KEY, PERIODS, SIGNALS

LABELS = [1, 2, 3, 4]
BUDGETS = [5, 25, 50, 100, 200]
N_SPLITS = 5
SEED = 42
MODEL = Path("models")
DATA = Path("data/processed")
FEATURES = [
    prefix + b
    for prefix in ("avg_", "sd_", *(f"from{x}_" for x, _ in PERIODS), "shift_")
    for b in SIGNALS
]
PARAMS = {
    "n_estimators": 85,
    "num_leaves": 15,
    "min_child_samples": 50,
    "learning_rate": 0.08,
    "class_weight": "balanced",
    "random_state": SEED,
    "n_jobs": 3,
    "deterministic": True,
    "force_col_wise": True,
    "verbosity": -1,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8"
    )


def spatial_splits(frame):
    """Aucun bloc de 64 × 64 pixels ne figure dans les deux ensembles d'un pli."""
    if frame.duplicated(KEY).any():
        raise ValueError("Pixel en double")
    blocks = frame[KEY].to_numpy() // 64
    groups = np.unique(blocks, axis=0, return_inverse=True)[1].ravel()
    yield from GroupKFold(n_splits=N_SPLITS).split(frame, groups=groups)


def fit(x, y):
    if sorted(np.unique(y)) != LABELS:
        raise ValueError("Les quatre classes sont requises")
    return lgb.LGBMClassifier(**PARAMS).fit(x, y)


def score(y, pred):
    return float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0))


def summarize(scores):
    return {"folds": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores))}


def validate_madrid(madrid):
    y = madrid.age_class.to_numpy()
    results = {}
    splits = list(spatial_splits(madrid))
    for variant, cols in [("spectral", BASE), ("temporal", FEATURES)]:
        pred = np.zeros(len(y), dtype=int)
        scores = []
        x = madrid[cols]
        for train, test in splits:
            clf = fit(x.iloc[train], y[train])
            pred[test] = clf.predict(x.iloc[test])
            scores.append(score(y[test], pred[test]))
        results[variant] = {
            **summarize(scores),
            "pooled": score(y, pred),
            "confusion": confusion_matrix(y, pred, labels=LABELS).tolist(),
        }
        print(variant, scores, flush=True)
    return results


def save_source(madrid, folder=MODEL):
    folder.mkdir(parents=True, exist_ok=True)
    clf = fit(madrid[FEATURES], madrid.age_class)
    path = folder / "madrid.txt"
    clf.booster_.save_model(str(path))
    save_json(
        folder / "manifest.json",
        {
            "format": "LightGBM",
            "version": lgb.__version__,
            "sha256": sha(path),
            "training_city": "Madrid",
            "pixels": len(madrid),
            "features": FEATURES,
            "parameters": PARAMS,
            "classes": LABELS,
            "cuts": {c: [v, 1984, 2004] for c, v in EVENTS.items()},
        },
    )
    return clf


def predict_proba(frame, folder=MODEL):
    meta = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    path = folder / "madrid.txt"
    if (
        meta["sha256"] != sha(path)
        or meta["features"] != FEATURES
        or meta["classes"] != LABELS
        or meta["cuts"] != {c: [v, 1984, 2004] for c, v in EVENTS.items()}
    ):
        raise ValueError("Modèle ou manifeste incohérent")
    if (
        set(FEATURES) - set(frame.columns)
        or frame.empty
        or frame[FEATURES].isna().all(axis=1).any()
    ):
        raise ValueError("Variables incomplètes ou pixel sans données")
    booster = lgb.Booster(model_file=str(path))
    if booster.feature_name() != FEATURES or booster.num_model_per_iteration() != 4:
        raise ValueError("Signature des variables ou classes incorrecte")
    return booster.predict(frame[FEATURES], num_threads=3, validate_features=True)


def draw_support(train, y, budget, seed):
    """À graine fixée, chaque budget contient le précédent."""
    rng = np.random.default_rng(seed)
    pools = [rng.permutation(train[y[train] == c]) for c in LABELS]
    if not 0 < budget <= min(map(len, pools)):
        raise ValueError("Budget incompatible avec les effectifs")
    return np.concatenate([pool[:budget] for pool in pools])


def transfer(amsterdam, source):
    # Les probabilités de Madrid deviennent quatre variables du classifieur local.
    x = np.column_stack([amsterdam[FEATURES], source])
    y = amsterdam.age_class.to_numpy()
    scores = {n: [] for n in [0, *BUDGETS]}
    for fold, (train, test) in enumerate(spatial_splits(amsterdam)):
        scores[0].append(score(y[test], source[test].argmax(1) + 1))
        for n in BUDGETS:
            support = draw_support(train, y, n, SEED + fold)
            local = ExtraTreesClassifier(n_estimators=120, random_state=SEED, n_jobs=3)
            local.fit(x[support], y[support])
            scores[n].append(score(y[test], local.predict(x[test])))
    return {str(n): summarize(values) for n, values in scores.items()}


def train():
    audit = json.loads((DATA / "audit.json").read_text(encoding="utf8"))
    madrid, amsterdam = [
        pd.read_parquet(DATA / f"{name}.parquet") for name in ("Madrid", "Amsterdam")
    ]
    results = validate_madrid(madrid)
    clf = save_source(madrid)
    for frame in (madrid, amsterdam):
        p = predict_proba(frame)
        np.testing.assert_allclose(p, clf.predict_proba(frame[FEATURES]), rtol=0, atol=1e-12)
    adaptation = transfer(amsterdam, p)
    print({n: round(r["mean"], 5) for n, r in adaptation.items()}, flush=True)
    Path("reports").mkdir(exist_ok=True)
    save_json(
        Path("reports/metrics.json"),
        {
            "data": audit,
            "spatial_madrid": results,
            "spatial_amsterdam": adaptation,
            "zero_shot_pooled": score(amsterdam.age_class, p.argmax(1) + 1),
            "model_sha256": sha(MODEL / "madrid.txt"),
        },
    )
