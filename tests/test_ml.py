import json

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score

from data_generator import engineer_features, generate_dataset
from inference_engine import METADATA_PATH, InferenceEngine


@pytest.fixture(scope="module")
def engine():
    return InferenceEngine()


@pytest.fixture(scope="module")
def unseen():
    """A fleet drawn with a seed that training never used."""
    return generate_dataset(n_samples=20_000, random_state=7, verbose=False)


def test_generator_is_reproducible_and_hits_the_target_rate():
    a = generate_dataset(n_samples=5_000, random_state=1, verbose=False)
    b = generate_dataset(n_samples=5_000, random_state=1, verbose=False)
    assert a.equals(b)
    assert a["failure"].mean() == pytest.approx(0.03, abs=0.002)
    assert a["temperature"].between(20, 100).all() and a["voltage"].between(195, 265).all()


def test_voltage_deviation_is_symmetric():
    df = generate_dataset(n_samples=2, verbose=False).assign(voltage=[210.0, 250.0])
    assert engineer_features(df)["voltage_deviation"].tolist() == [20.0, 20.0]


def test_saved_model_generalises_to_an_unseen_fleet(engine, unseen):
    X = engine.scaler.transform(engineer_features(unseen)[engine.feature_cols].to_numpy(np.float32))
    p = engine.model.predict_proba(X)[:, 1]
    y = unseen["failure"]
    assert roc_auc_score(y, p) > 0.98
    assert average_precision_score(y, p) > 0.75
    assert recall_score(y, p >= engine.threshold) > 0.88


def test_threshold_comes_from_metadata(engine):
    with open(METADATA_PATH) as f:
        assert engine.threshold == json.load(f)["cost_opt_threshold"]


def test_risk_levels_agree_with_flags(engine, unseen):
    fleet = engine.generate_fleet_recommendations(unseen.head(3_000))
    for r in fleet.recommendations:
        assert r.flagged == (r.risk_level == "critical")
        assert sum(c.contribution_pct for c in r.top_contributors) <= 100.5


def test_a_cold_charger_is_not_blamed_on_heat(engine, unseen):
    row = unseen.head(1).assign(temperature=25.0, voltage=264.0, usage_hours=790.0, error_count=28)
    rec = engine.generate_fleet_recommendations(row).recommendations[0]
    assert "temperature" not in [c.key for c in rec.top_contributors]
