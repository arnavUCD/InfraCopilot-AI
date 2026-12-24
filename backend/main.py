"""FastAPI service: scores a synthetic fleet once at startup and serves it to the dashboard.

Run from the repository root:

    uvicorn backend.main:app --port 8000

Response models mirror frontend/lib/types.ts.
"""
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))

from data_generator import FLEET_SEED, engineer_features, generate_dataset  # noqa: E402
from inference_engine import (  # noqa: E402
    AVG_DOWNTIME_HRS,
    DOWNTIME_COST_PER_HR,
    PREVENTIVE_MAINT_COST,
    ChargerRec,
    InferenceEngine,
)

RiskLevel = Literal["critical", "warning", "safe"]
LEVELS: tuple[RiskLevel, ...] = ("critical", "warning", "safe")
METRICS = ("temperature", "voltage", "usage_hours", "error_count",
           "thermal_stress", "voltage_deviation", "error_density", "risk_pressure")


# ── Response models ──────────────────────────────────────────────────────────
class PrimaryMetric(BaseModel):
    failure_recall: float


class FleetSummary(BaseModel):
    total_chargers: int
    flagged_count: int
    critical_count: int
    warning_count: int
    safe_count: int
    total_potential_savings_usd: float
    model_threshold: float
    model_version: str
    primary_metric: PrimaryMetric


class ChargerListItem(BaseModel):
    charger_id: str
    risk_probability: float
    risk_percent: float
    risk_level: RiskLevel
    flagged: bool
    top_cause: str
    action_summary: str
    estimated_savings_usd: float


class FleetRecommendations(BaseModel):
    page: int
    limit: int
    total: int
    items: list[ChargerListItem]


class Contributor(BaseModel):
    name: str
    percent: float
    value: float


class Diagnosis(BaseModel):
    cause: str
    percent: float
    evidence: str


class Recommendation(BaseModel):
    summary: str
    diagnosis: list[Diagnosis]
    actions: list[str]
    urgency: Literal["immediate", "soon", "monitor"]


class ChargerDetail(BaseModel):
    charger_id: str
    risk_probability: float
    risk_level: RiskLevel
    flagged: bool
    time_to_failure: Literal["within_24h", "within_1_week", "none"]
    confidence: Literal["high", "medium", "low"]
    estimated_savings_usd: float
    metrics: dict[str, float]
    contributors: list[Contributor]
    recommendation: Recommendation


class CauseCount(BaseModel):
    cause: str
    count: int


class LevelSavings(BaseModel):
    level: str
    savings: float


class LevelCount(BaseModel):
    level: str
    count: int


class Insights(BaseModel):
    top_causes: list[CauseCount]
    savings_by_risk: list[LevelSavings]
    risk_distribution: list[LevelCount]


# ── Fleet state ──────────────────────────────────────────────────────────────
class Fleet:
    """One scored fleet, held in memory and already sorted by risk."""

    def __init__(self, size: int) -> None:
        self.engine = InferenceEngine()
        sensors = generate_dataset(n_samples=size, random_state=FLEET_SEED, verbose=False)
        scored = self.engine.generate_fleet_recommendations(sensors)
        self.summary = scored.summary
        self.records: dict[str, ChargerRec] = {r.charger_id: r for r in scored.recommendations}
        self.features = engineer_features(sensors).set_index("charger_id")
        self.table = pd.DataFrame({
            "charger_id": [r.charger_id for r in scored.recommendations],
            "probability": [r.failure_probability for r in scored.recommendations],
            "risk_level": [str(r.risk_level) for r in scored.recommendations],
            "top_cause": [r.top_cause for r in scored.recommendations],
            "savings": [r.estimated_savings_usd for r in scored.recommendations],
        })


FLEET: Fleet | None = None


def fleet() -> Fleet:
    if FLEET is None:
        raise HTTPException(503, "Fleet is still being scored")
    return FLEET


@asynccontextmanager
async def lifespan(_: FastAPI):
    global FLEET
    FLEET = Fleet(int(os.getenv("FLEET_SIZE", "50000")))
    yield


app = FastAPI(title="InfraCopilot API", version="1.0.0", lifespan=lifespan)


# ── Routes ───────────────────────────────────────────────────────────────────
@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model")
def model_metadata() -> dict:
    """Training metadata exactly as train_model.py wrote it."""
    return fleet().engine.metadata


@app.get("/fleet/summary", response_model=FleetSummary)
def summary():
    f = fleet()
    s, meta = f.summary, f.engine.metadata
    return FleetSummary(
        total_chargers=s.total_chargers,
        flagged_count=s.flagged_count,
        critical_count=s.critical_count,
        warning_count=s.warning_count,
        safe_count=s.safe_count,
        total_potential_savings_usd=s.total_savings_usd,
        model_threshold=f.engine.threshold,
        model_version=meta["model_version"],
        primary_metric=PrimaryMetric(failure_recall=meta["metrics"]["failure_recall"]),
    )


@app.get("/fleet/recommendations", response_model=FleetRecommendations)
def recommendations(
    page: int = Query(1, ge=1),
    limit: int = Query(50, ge=1, le=200),
    risk: Literal["all", "critical", "warning", "safe"] = "all",
    sort: Literal["risk_desc", "savings_desc", "charger_id"] = "risk_desc",
    query: str = Query("", max_length=40),
):
    f = fleet()
    rows = f.table  # sorted by risk when built
    if risk != "all":
        rows = rows[rows["risk_level"] == risk]
    if query.strip():
        rows = rows[rows["charger_id"].str.contains(query.strip().upper(), regex=False)]
    if sort == "savings_desc":
        rows = rows.sort_values("savings", ascending=False, kind="stable")
    elif sort == "charger_id":
        rows = rows.sort_values("charger_id")

    start = (page - 1) * limit
    records = (f.records[i] for i in rows["charger_id"].iloc[start : start + limit])
    items = [
        ChargerListItem(
            charger_id=r.charger_id,
            risk_probability=r.failure_probability,
            risk_percent=r.risk_score_pct,
            risk_level=str(r.risk_level),
            flagged=r.flagged,
            top_cause=r.top_cause,
            action_summary=r.recommended_action,
            estimated_savings_usd=r.estimated_savings_usd,
        )
        for r in records
    ]
    return FleetRecommendations(page=page, limit=limit, total=len(rows), items=items)


@app.get("/fleet/charger/{charger_id}", response_model=ChargerDetail)
def charger(charger_id: str):
    f = fleet()
    r = f.records.get(charger_id.upper())
    if r is None:
        raise HTTPException(404, f"Charger {charger_id} not found")

    p = r.failure_probability
    if r.risk_level == "safe":
        text = f"{r.charger_id} scores {r.risk_score_pct}%, below the warning band. No action needed."
    else:
        text = (f"{r.charger_id} scores {r.risk_score_pct}% against a {f.engine.threshold:.0%} alert threshold. "
                f"Largest contributor: {r.top_cause.lower()}.")
    action = r.recommended_action.removeprefix("URGENT: ").removeprefix("Schedule soon: ")
    steps = [s.strip().rstrip(".") for s in action.replace(". ", "; ").split(";")]

    return ChargerDetail(
        charger_id=r.charger_id,
        risk_probability=p,
        risk_level=str(r.risk_level),
        flagged=r.flagged,
        time_to_failure="within_24h" if p >= 0.85 else "within_1_week" if p >= 0.5 else "none",
        confidence=r.confidence.lower(),
        estimated_savings_usd=r.estimated_savings_usd,
        metrics={k: round(float(f.features.at[r.charger_id, k]), 4) for k in METRICS},
        contributors=[Contributor(name=c.key, percent=c.contribution_pct, value=c.value) for c in r.top_contributors],
        recommendation=Recommendation(
            summary=text,
            diagnosis=[] if r.risk_level == "safe" else [
                Diagnosis(cause=c.factor, percent=c.contribution_pct, evidence=f"{c.value:g} {c.unit}")
                for c in r.top_contributors
            ],
            actions=[s[0].upper() + s[1:] for s in steps if s],
            urgency=r.urgency if r.urgency in ("immediate", "soon") else "monitor",
        ),
    )


@app.get("/fleet/insights", response_model=Insights)
def insights(downtime_cost: float = Query(DOWNTIME_COST_PER_HR, ge=0, le=10_000)):
    """Fleet aggregates. `downtime_cost` re-prices the modeled savings ($ per hour)."""
    t = fleet().table
    actionable = t[t["risk_level"] != "safe"]
    # Same formula as inference_engine._savings, with a variable hourly cost.
    avoided = t["probability"] * AVG_DOWNTIME_HRS * downtime_cost - PREVENTIVE_MAINT_COST
    savings = avoided.clip(lower=0).where(t["probability"] >= 0.35, 0.0)
    return Insights(
        top_causes=[CauseCount(cause=c, count=int(n)) for c, n in actionable["top_cause"].value_counts().items()],
        savings_by_risk=[
            LevelSavings(level=lv.capitalize(), savings=round(float(savings[t["risk_level"] == lv].sum()), 2))
            for lv in LEVELS
        ],
        risk_distribution=[
            LevelCount(level=lv.capitalize(), count=int((t["risk_level"] == lv).sum())) for lv in LEVELS
        ],
    )
