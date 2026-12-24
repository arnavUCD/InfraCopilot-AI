import pytest
from fastapi.testclient import TestClient

from backend.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_summary_counts_add_up(client):
    s = client.get("/fleet/summary").json()
    assert s["total_chargers"] == 5000
    assert s["critical_count"] + s["warning_count"] + s["safe_count"] == s["total_chargers"]
    assert s["flagged_count"] == s["critical_count"]
    assert s["primary_metric"]["failure_recall"] == client.get("/model").json()["metrics"]["failure_recall"]


def test_recommendations_filter_sort_and_paginate(client):
    first = client.get("/fleet/recommendations", params={"limit": 20}).json()
    second = client.get("/fleet/recommendations", params={"limit": 20, "page": 2}).json()
    risks = [i["risk_probability"] for i in first["items"] + second["items"]]
    assert risks == sorted(risks, reverse=True) and len(risks) == 40

    warning = client.get("/fleet/recommendations", params={"risk": "warning"}).json()
    assert {i["risk_level"] for i in warning["items"]} == {"warning"}

    by_id = client.get("/fleet/recommendations", params={"sort": "charger_id"}).json()
    assert by_id["items"][0]["charger_id"] == "CHG-000001"

    found = client.get("/fleet/recommendations", params={"query": "chg-000042"}).json()
    assert [i["charger_id"] for i in found["items"]] == ["CHG-000042"]


def test_page_past_the_end_is_empty(client):
    body = client.get("/fleet/recommendations", params={"page": 9999}).json()
    assert body["items"] == [] and body["total"] == 5000


def test_detail_matches_the_list(client):
    item = client.get("/fleet/recommendations", params={"limit": 1}).json()["items"][0]
    detail = client.get(f"/fleet/charger/{item['charger_id']}").json()
    assert detail["risk_probability"] == item["risk_probability"]
    assert detail["recommendation"]["urgency"] == "immediate"
    assert detail["contributors"] and detail["recommendation"]["actions"]


def test_unknown_charger_is_404(client):
    assert client.get("/fleet/charger/CHG-999999").status_code == 404


def test_bad_parameters_are_rejected(client):
    assert client.get("/fleet/recommendations", params={"risk": "nope"}).status_code == 422
    assert client.get("/fleet/recommendations", params={"limit": 5000}).status_code == 422


def test_insights_agree_with_summary_and_reprice(client):
    summary = client.get("/fleet/summary").json()
    base = client.get("/fleet/insights").json()
    assert sum(r["savings"] for r in base["savings_by_risk"]) == pytest.approx(
        summary["total_potential_savings_usd"], abs=1
    )
    assert sum(r["count"] for r in base["risk_distribution"]) == summary["total_chargers"]
    free = client.get("/fleet/insights", params={"downtime_cost": 0}).json()
    assert sum(r["savings"] for r in free["savings_by_risk"]) == 0
