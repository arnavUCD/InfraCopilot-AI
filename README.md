# InfraCopilot AI

[![CI](https://github.com/arnavUCD/InfraCopilot-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/arnavUCD/InfraCopilot-AI/actions/workflows/ci.yml)

InfraCopilot scores a fleet of 50,000 simulated EV chargers for failure risk, shows what is driving each score, and recommends a maintenance action. It started as a SacHacks team project for the Data Pigeon AI Incident Response Challenge.

![Fleet dashboard](docs/dashboard.png)

**All data is synthetic.** No real chargers, telemetry or money are involved. See [Limits](#limits) before reading anything into the numbers.

## Results

Scored on 10,000 held-out test chargers. They were not used for training or threshold tuning:

| | Logistic regression (used) | Random forest |
|---|---|---|
| ROC-AUC | **0.991** | 0.988 |
| PR-AUC (3% base rate) | **0.815** | 0.735 |
| Recall at chosen threshold | 93.3% | 97.3% |
| Precision at chosen threshold | 46.1% | 34.1% |
| Modeled cost avoided | $319,650 of $360,000 | $322,200 of $360,000 |

On validation the two models cost almost the same ($26,550 for logistic regression, $26,350 for the forest). Logistic regression was chosen for its better PR-AUC there (0.859 against 0.817). That rule was settled after both models' test scores had been seen, so treat the choice between them as a judgment call rather than a blind selection. It also lets the app explain a score exactly, because each feature's contribution is just its coefficient times its scaled value.

Every number above is in [`ml/models_v5/metadata.json`](ml/models_v5/metadata.json), which the training script writes. The API reads its threshold and recall from the same file.

## How it works

```mermaid
flowchart LR
    G["ml/data_generator.py<br/>synthetic sensors, 3% failures"] --> T["ml/train_model.py<br/>64/16/20 split · SMOTE · cost sweep"]
    T --> M["ml/models_v5/<br/>model · scaler · metadata"]
    M --> E["ml/inference_engine.py<br/>score · explain · recommend"]
    G -- "new fleet, unseen seed" --> E
    E --> A["backend/<br/>FastAPI"]
    A --> F["frontend/<br/>Next.js dashboard"]
```

- **Imbalance.** 3% of chargers fail. In the training split, healthy chargers are undersampled to 10:1 and SMOTE then brings the ratio to 2:1. Validation and test keep the natural rate.
- **Cost-aware threshold.** A missed failure is assumed to cost $1,200 and a false alarm $50. The threshold (0.70) minimizes that cost on validation data. This is why precision is low by design: at 24:1, a false alarm is cheap.
- **Explanations.** Only factors that raise a charger's risk are listed. A cold charger is never blamed on overheating, and [a test](tests/test_ml.py) checks that.
- **Unseen fleet.** The dashboard scores a fleet generated with a different random seed from the training data.

![Charger detail](docs/charger.png)

## Run it

You need Python 3.13 and Node 22. The trained model is committed, so there is no training step.

```bash
git clone https://github.com/arnavUCD/InfraCopilot-AI.git
cd InfraCopilot-AI

python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --port 8000
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev        # http://localhost:3000
```

Set `BACKEND_URL` if the API is not at `http://127.0.0.1:8000`, and `FLEET_SIZE` to score fewer chargers.

```bash
python ml/main.py    # regenerate the data, retrain, and rewrite ml/models_v5/
python -m pytest     # model, explanation and API tests
```

## API

| Endpoint | Returns |
|---|---|
| `GET /fleet/summary` | Counts by risk level, modeled savings, model version and test recall |
| `GET /fleet/recommendations` | Ranked chargers; `page`, `limit`, `risk`, `sort`, `query` |
| `GET /fleet/charger/{id}` | Sensors, contributing factors and recommended actions |
| `GET /fleet/insights` | Leading factors and savings; `downtime_cost` re-prices the savings |
| `GET /model` | The full training metadata |

Interactive docs are at `http://127.0.0.1:8000/docs`.

![Insights](docs/insights.png)

## Limits

- **The model recovers a rule we wrote.** Failures come from a weighted sum of the four sensors plus noise. High scores show that the pipeline works, not that it would predict failures on a real fleet.
- **Savings are modeled.** They come from assumed costs ($150 per hour, 8 hours of downtime, $200 per visit) and count every charger scoring 35% or more, including false alarms.
- **Scores rank chargers. They are not calibrated probabilities.** Resampling pushes them up.
- **Response windows such as "within 24 hours" are score bands.** The data has no time dimension, so nothing here forecasts when a charger fails.

A real deployment would start with labeled maintenance history, a time-based split and calibration.

## Credits

A SacHacks team project.

- **[Arnav Sharma](https://github.com/arnavUCD):** machine learning pipeline and API
- **Aaditya Grover:** frontend, used under the [MIT license in `frontend/`](frontend/LICENSE)

The rest of the repository is under the [MIT license](LICENSE).
