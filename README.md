# Algeria vs Argentina — 2026 World Cup Match Predictor

A machine learning pipeline that predicts the outcome of an international football match using historical data, Elo ratings, and XGBoost.

Built for the hypothetical Algeria vs Argentina group-stage match at the 2026 FIFA World Cup (June 25, 2026 — USA, neutral venue).

---

## How it works

The model is trained on over 45,000 international matches since 1993. For each match in the training set, it computes a set of features **strictly from data available before that match** (no data leakage). It then trains an XGBoost classifier to predict one of three outcomes: team A wins, draw, or team B wins.

### Feature engineering

| Feature group | Details |
|---|---|
| **Elo ratings** | Per-team Elo updated chronologically. K-factor varies by competition (60 for WC, 20 for friendlies). |
| **Recent form (5 matches)** | Win/draw/loss rate, goals scored/conceded per game |
| **Recent form (10 matches)** | Same as above, wider window |
| **Head-to-head** | Historical win/draw/loss rate between the two specific teams |
| **Competition weight** | Ordinal scale 1–5 (Friendly → World Cup) |
| **Home/neutral venue** | Binary flag from dataset |
| **Rest days** | Days since each team's last match |
| **Temporal features** | Year and month of the match |

### Model

- **Algorithm**: XGBoost (`multi:softprob`, 3 classes)
- **Split**: Chronological 80/20 — no shuffling, train always precedes test
- **Evaluation**: Accuracy + Log Loss (last 2000 matches)

---

## Setup

**1. Create a virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Download the data**

```bash
python download_data.py
```

**4. Run the prediction**

```bash
python predict.py
```

---

## Output

The script prints model metrics and the match prediction to stdout:

```
Loaded 47,832 matches (1993 to 2025)
Elo — Algeria: 1823 | Argentina: 1970
Computing recent form...
Recent form done.

Model performance:
  Accuracy : 0.533
  Log Loss : 1.1541

--- Algeria vs Argentina | 2026 World Cup ---
  Algeria win :   4.51%
  Draw        :   8.84%
  Argentina   :  86.65%

  Elo Algeria  : 1823
  Elo Argentina: 1970

Results saved to data/prediction_results.json
```

The JSON output (`data/prediction_results.json`) contains all values in a structured format for downstream use:

```json
{
  "p_alg": 4.51,
  "p_draw": 8.84,
  "p_arg": 86.65,
  "elo_alg": 1823.0,
  "elo_arg": 1970.0,
  "accuracy": 53.3,
  "log_loss": 1.1541
}
```

---

## Data source

All match data comes from the open-source dataset maintained by [@martj42](https://github.com/martj42/international_results) on GitHub:

- `results.csv` — match results since 1872
- `shootouts.csv` — penalty shootout outcomes
- `goalscorers.csv` — individual goalscorer data

Only matches from **1993 onward** are used for training.

---
