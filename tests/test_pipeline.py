"""Contrats de données et parité du modèle, y compris sans les données du concours."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from building_age.features import BANDS, KEY, classes, transform
from building_age.model import (
    DATA,
    FEATURES,
    MODEL,
    draw_support,
    predict_proba,
    save_source,
    score,
    sha,
    spatial_splits,
)


def sample():
    d = {
        "city": ["Madrid"] * 3,
        "px_key": [0, 1, 0],
        "py_key": [12] * 3,
        "year": [1984, 1999, 2025],
        "weighted_mean_year": [1960.0, 2010.0, 1960.0],
    }
    for i in (1, 2, 3):
        d[f"qa_valid_{i}"] = [True, True, True]
        for b in BANDS:
            d[f"{b}_{i}"] = [float(i), 3.0, 5.0]
    d["Blue_1"] = [16000.0, 3.0, 5.0]
    d["Red_2"] = [np.nan, 3.0, 5.0]
    return pd.DataFrame(d)


@pytest.mark.parametrize("city,cut", [("Madrid", 1960), ("Amsterdam", 1945)])
def test_class_boundaries(city, cut):
    assert list(classes([cut, cut + 0.1, 1984, 1984.1, 2004, 2005], city)) == [1, 2, 2, 3, 3, 4]
    with pytest.raises(ValueError):
        classes([np.nan], city)


def test_consistent_slot_and_no_target_needed(tmp_path):
    d = sample()
    file = tmp_path / "test.parquet"
    d.to_parquet(file, index=False)
    data, audit = transform(file, "Madrid", labels=True)
    assert audit["pixels"] == 2 and audit["valid_rows"] == 3
    assert list(data.age_class) == [1, 4]
    assert list(data[FEATURES].columns) == FEATURES
    assert data.loc[0, "from1984_Green"] == 3
    assert data.loc[0, "shift_Red"] == 2
    assert data.loc[0, "avg_Blue"] == 4
    d.drop(columns="weighted_mean_year").to_parquet(file)
    unlabelled, _ = transform(file, "Madrid")
    pd.testing.assert_frame_equal(data.drop(columns="age_class"), unlabelled)
    assert set(unlabelled.columns) == set(KEY + FEATURES)


@pytest.mark.parametrize(
    "case", ["missing", "duplicate", "conflict", "wrong-city", "out-of-range"]
)
def test_fail_on_invalid_source(tmp_path, case):
    d = sample()
    if case == "missing":
        d = d.drop(columns="Red_2")
    if case == "duplicate":
        d = pd.concat([d, d.iloc[:1]])
    if case == "conflict":
        d.loc[0, "weighted_mean_year"] = 2012
    if case == "wrong-city":
        d.loc[0, "city"] = "Amsterdam"
    if case == "out-of-range":
        d.loc[0, "year"] = 2026
    d.to_parquet(tmp_path / "bad.parquet", index=False)
    with pytest.raises(ValueError):
        transform(tmp_path / "bad.parquet", "Madrid", labels=True)


def test_empty_pixel_audit(tmp_path):
    d = sample()
    for i in (1, 2, 3):
        d.loc[1, f"qa_valid_{i}"] = False
    d.to_parquet(tmp_path / "bad.parquet")
    pixels, audit = transform(tmp_path / "bad.parquet", "Madrid")
    assert audit["excluded_pixels"] == 1 and len(pixels) == 1


def test_blocks_and_support():
    d = pd.DataFrame(
        {"px_key": np.repeat(np.arange(20) * 64, 4), "py_key": np.tile(np.arange(4), 20)}
    )
    y = d.py_key.to_numpy() + 1
    seen = []
    for tr, te in spatial_splits(d):
        assert not set(d.iloc[tr].px_key) & set(d.iloc[te].px_key)
        a = draw_support(tr, y, 2, 42)
        b = draw_support(tr, y, 3, 42)
        assert set(a) < set(b) <= set(tr)
        assert np.bincount(y[b]).tolist() == [0, 3, 3, 3, 3]
        seen.extend(te)
        with pytest.raises(ValueError):
            draw_support(tr, y, 50, 42)
    assert sorted(seen) == list(range(len(d)))


def test_released_artifact_and_order():
    report = json.loads(Path("reports/metrics.json").read_text())
    assert sha(MODEL / "madrid.txt") == report["model_sha256"]
    assert len(set(FEATURES)) == 70
    assert set(FEATURES).isdisjoint(
        {*KEY, "year", "city", "age_class", "weighted_mean_year", "pixel_id"}
    )
    frame = pd.DataFrame(np.ones((2, 70)), columns=FEATURES)
    probs = predict_proba(frame)
    assert probs.shape == (2, 4)
    np.testing.assert_allclose(probs.sum(axis=1), 1)
    np.testing.assert_array_equal(
        probs, predict_proba(frame[FEATURES[::-1]].assign(age_class=[1, 4]))
    )
    with pytest.raises(ValueError):
        predict_proba(frame.iloc[:, 1:])


def test_modified_model_refused(tmp_path):
    for name in ["manifest.json", "madrid.txt"]:
        shutil.copyfile(MODEL / name, tmp_path / name)
    (tmp_path / "madrid.txt").write_bytes(b"modified")
    with pytest.raises(ValueError, match="incohérent"):
        predict_proba(pd.DataFrame(), tmp_path)


def test_paired_history():
    history = json.loads(Path("reports/history.json").read_text())
    assert set(map(int, history)) == {5, 10, 25, 50, 100, 200}
    for item in history.values():
        pairs = np.asarray(item["pairs"])
        assert pairs.shape == (10, 2)
        np.testing.assert_allclose(pairs.mean(axis=0), [item["v24"], item["v26"]], atol=0.00011)
        assert abs(pairs[:, 1].std() - item["std"]) < 0.00011
        assert abs(item["v26"] - item["v24"] - item["gain"]) < 0.00011


@pytest.mark.skipif(
    not (DATA / "Madrid.parquet").exists(), reason="Requiert les Parquet préparés du hackathon"
)
def test_real_parity(tmp_path):
    madrid = pd.read_parquet(DATA / "Madrid.parquet")
    amsterdam = pd.read_parquet(DATA / "Amsterdam.parquet")
    fitted = save_source(madrid, tmp_path)
    for frame in [madrid, amsterdam]:
        expected = fitted.predict_proba(frame[FEATURES])
        for folder in (tmp_path, MODEL):
            np.testing.assert_allclose(expected, predict_proba(frame, folder), rtol=0, atol=1e-12)
    report = json.loads(Path("reports/metrics.json").read_text())
    assert score(amsterdam.age_class, expected.argmax(axis=1) + 1) == pytest.approx(
        report["zero_shot_pooled"]
    )
