import json
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# Config

TEAM_A = "Algeria"
TEAM_B = "Argentina"
MATCH_DATE = pd.Timestamp("2026-06-25")

COMPETITION_K = {
    "FIFA World Cup": 60,
    "Copa América": 50,
    "Africa Cup of Nations": 50,
    "UEFA Euro": 50,
    "FIFA World Cup qualification": 40,
    "Copa América qualification": 35,
    "Africa Cup of Nations qualification": 35,
    "Friendly": 20,
}

FEATURES = [
    "elo_a", "elo_b", "elo_diff",
    "w5a", "d5a", "l5a", "gf5a", "ga5a",
    "w5b", "d5b", "l5b", "gf5b", "ga5b",
    "w10a", "d10a", "l10a", "gf10a", "ga10a",
    "w10b", "d10b", "l10b", "gf10b", "ga10b",
    "h2h_wins_a", "h2h_draws", "h2h_wins_b",
    "comp_weight", "is_neutral",
    "year", "month",
    "rest_a", "rest_b", "rest_diff",
]


# Load data


df = pd.read_csv("data/results.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)
df = df[df["date"].dt.year >= 1993].copy()
df.rename(columns={
    "home_team": "team_a",
    "away_team": "team_b",
    "home_score": "score_a",
    "away_score": "score_b",
}, inplace=True)

print(f"Loaded {len(df):,} matches (1993 to 2025)")

# Elo engine

def get_k(tournament):
    for key, k in COMPETITION_K.items():
        if key.lower() in str(tournament).lower():
            return k
    return 30


def expected_score(elo_a, elo_b):
    return 1 / (1 + 10 ** ((elo_b - elo_a) / 400))


elo_ratings = {}


def get_elo(team):
    return elo_ratings.get(team, 1500)


elo_a_list, elo_b_list = [], []

for _, row in df.iterrows():
    a, b = row["team_a"], row["team_b"]
    elo_a = get_elo(a)
    elo_b = get_elo(b)

    elo_a_list.append(elo_a)
    elo_b_list.append(elo_b)

    score_a, score_b = row["score_a"], row["score_b"]

    if score_a > score_b:
        result_a, result_b = 1, 0
    elif score_a < score_b:
        result_a, result_b = 0, 1
    else:
        result_a, result_b = 0.5, 0.5

    K = get_k(row["tournament"])
    exp_a = expected_score(elo_a, elo_b)
    exp_b = 1 - exp_a

    elo_ratings[a] = elo_a + K * (result_a - exp_a)
    elo_ratings[b] = elo_b + K * (result_b - exp_b)

df["elo_a"] = elo_a_list
df["elo_b"] = elo_b_list
df["elo_diff"] = df["elo_a"] - df["elo_b"]

print(f"Elo — Algeria: {get_elo('Algeria'):.0f} | Argentina: {get_elo('Argentina'):.0f}")

# Recent form (last 5 and 10 matches)

def compute_form(data, team, date, window):
    past = data[
        ((data["team_a"] == team) | (data["team_b"] == team)) &
        (data["date"] < date)
    ].tail(window)

    wins = draws = losses = gf = ga = 0
    for _, r in past.iterrows():
        if r["team_a"] == team:
            gf += r["score_a"]
            ga += r["score_b"]
            if r["score_a"] > r["score_b"]:
                wins += 1
            elif r["score_a"] == r["score_b"]:
                draws += 1
            else:
                losses += 1
        else:
            gf += r["score_b"]
            ga += r["score_a"]
            if r["score_b"] > r["score_a"]:
                wins += 1
            elif r["score_b"] == r["score_a"]:
                draws += 1
            else:
                losses += 1

    n = max(len(past), 1)
    return wins / n, draws / n, losses / n, gf / n, ga / n


# Only compute form on the last 2000 matches for speed
print("Computing recent form...")
recent_df = df.tail(2000).copy()

form_cols = [
    "w5a", "d5a", "l5a", "gf5a", "ga5a",
    "w5b", "d5b", "l5b", "gf5b", "ga5b",
    "w10a", "d10a", "l10a", "gf10a", "ga10a",
    "w10b", "d10b", "l10b", "gf10b", "ga10b",
]
for col in form_cols:
    recent_df[col] = 0.0

for idx, row in recent_df.iterrows():
    w, d, l, gf, ga = compute_form(df, row["team_a"], row["date"], 5)
    recent_df.at[idx, "w5a"] = w
    recent_df.at[idx, "d5a"] = d
    recent_df.at[idx, "l5a"] = l
    recent_df.at[idx, "gf5a"] = gf
    recent_df.at[idx, "ga5a"] = ga

    w, d, l, gf, ga = compute_form(df, row["team_b"], row["date"], 5)
    recent_df.at[idx, "w5b"] = w
    recent_df.at[idx, "d5b"] = d
    recent_df.at[idx, "l5b"] = l
    recent_df.at[idx, "gf5b"] = gf
    recent_df.at[idx, "ga5b"] = ga

    w, d, l, gf, ga = compute_form(df, row["team_a"], row["date"], 10)
    recent_df.at[idx, "w10a"] = w
    recent_df.at[idx, "d10a"] = d
    recent_df.at[idx, "l10a"] = l
    recent_df.at[idx, "gf10a"] = gf
    recent_df.at[idx, "ga10a"] = ga

    w, d, l, gf, ga = compute_form(df, row["team_b"], row["date"], 10)
    recent_df.at[idx, "w10b"] = w
    recent_df.at[idx, "d10b"] = d
    recent_df.at[idx, "l10b"] = l
    recent_df.at[idx, "gf10b"] = gf
    recent_df.at[idx, "ga10b"] = ga

print("Recent form done.")

# Head-to-head history

def get_h2h(data, team_a, team_b, before_date):
    mask = (
        ((data["team_a"] == team_a) & (data["team_b"] == team_b)) |
        ((data["team_a"] == team_b) & (data["team_b"] == team_a))
    ) & (data["date"] < before_date)

    h2h = data[mask]
    wins_a = draws = wins_b = 0

    for _, r in h2h.iterrows():
        if r["team_a"] == team_a:
            if r["score_a"] > r["score_b"]:
                wins_a += 1
            elif r["score_a"] == r["score_b"]:
                draws += 1
            else:
                wins_b += 1
        else:
            if r["score_b"] > r["score_a"]:
                wins_a += 1
            elif r["score_b"] == r["score_a"]:
                draws += 1
            else:
                wins_b += 1

    total = max(len(h2h), 1)
    return wins_a / total, draws / total, wins_b / total


h2h_a, h2h_d, h2h_b = [], [], []
for _, row in recent_df.iterrows():
    wa, d, wb = get_h2h(df, row["team_a"], row["team_b"], row["date"])
    h2h_a.append(wa)
    h2h_d.append(d)
    h2h_b.append(wb)

recent_df["h2h_wins_a"] = h2h_a
recent_df["h2h_draws"] = h2h_d
recent_df["h2h_wins_b"] = h2h_b

# Competition weight

def tournament_weight(t):
    t = str(t).lower()
    if "world cup" in t and "qualif" not in t:
        return 5
    if "copa" in t:
        return 4
    if "africa cup" in t or "afcon" in t:
        return 4
    if "euro" in t:
        return 4
    if "qualif" in t or "nations" in t:
        return 3
    return 1


recent_df["comp_weight"] = recent_df["tournament"].apply(tournament_weight)

# Home advantage + temporal features

recent_df["is_neutral"] = recent_df["neutral"].astype(int)
recent_df["year"] = recent_df["date"].dt.year
recent_df["month"] = recent_df["date"].dt.month


# Days of rest since last match

def days_rest(data, team, date):
    past = data[
        ((data["team_a"] == team) | (data["team_b"] == team)) &
        (data["date"] < date)
    ]
    if past.empty:
        return 30   
    return (date - past["date"].max()).days


recent_df["rest_a"] = recent_df.apply(lambda r: days_rest(df, r["team_a"], r["date"]), axis=1)
recent_df["rest_b"] = recent_df.apply(lambda r: days_rest(df, r["team_b"], r["date"]), axis=1)
recent_df["rest_diff"] = recent_df["rest_a"] - recent_df["rest_b"]

# Target: 0 = team_a wins, 1 = draw, 2 = team_b wins

def get_result(row):
    if row["score_a"] > row["score_b"]:
        return 0
    if row["score_a"] == row["score_b"]:
        return 1
    return 2


recent_df["result"] = recent_df.apply(get_result, axis=1)

# Train model

cut = int(len(recent_df) * 0.8)
train = recent_df.iloc[:cut].dropna(subset=FEATURES)
test = recent_df.iloc[cut:].dropna(subset=FEATURES)

X_train, y_train = train[FEATURES], train["result"]
X_test, y_test = test[FEATURES], test["result"]

model = XGBClassifier(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="multi:softprob",
    num_class=3,
    eval_metric="mlogloss",
    random_state=42,
    verbosity=0,
)
model.fit(X_train, y_train, verbose=False)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

acc = accuracy_score(y_test, y_pred)
ll = log_loss(y_test, y_proba, labels=[0, 1, 2])

print(f"\nModel performance:")
print(f"  Accuracy : {acc:.3f}")
print(f"  Log Loss : {ll:.4f}")

# Predict Algeria vs Argentina


elo_alg = get_elo(TEAM_A)
elo_arg = get_elo(TEAM_B)

w5a, d5a, l5a, gf5a, ga5a = compute_form(df, TEAM_A, MATCH_DATE, 5)
w5b, d5b, l5b, gf5b, ga5b = compute_form(df, TEAM_B, MATCH_DATE, 5)
w10a, d10a, l10a, gf10a, ga10a = compute_form(df, TEAM_A, MATCH_DATE, 10)
w10b, d10b, l10b, gf10b, ga10b = compute_form(df, TEAM_B, MATCH_DATE, 10)

h2h_wa, h2h_d, h2h_wb = get_h2h(df, TEAM_A, TEAM_B, MATCH_DATE)
rest_alg = days_rest(df, TEAM_A, MATCH_DATE)
rest_arg = days_rest(df, TEAM_B, MATCH_DATE)

match_features = pd.DataFrame([{
    "elo_a": elo_alg, "elo_b": elo_arg, "elo_diff": elo_alg - elo_arg,
    "w5a": w5a, "d5a": d5a, "l5a": l5a, "gf5a": gf5a, "ga5a": ga5a,
    "w5b": w5b, "d5b": d5b, "l5b": l5b, "gf5b": gf5b, "ga5b": ga5b,
    "w10a": w10a, "d10a": d10a, "l10a": l10a, "gf10a": gf10a, "ga10a": ga10a,
    "w10b": w10b, "d10b": d10b, "l10b": l10b, "gf10b": gf10b, "ga10b": ga10b,
    "h2h_wins_a": h2h_wa, "h2h_draws": h2h_d, "h2h_wins_b": h2h_wb,
    "comp_weight": 5,   # World Cup
    "is_neutral": 1,    # Neutral venue (USA)
    "year": 2026, "month": 6,
    "rest_a": rest_alg, "rest_b": rest_arg,
    "rest_diff": rest_alg - rest_arg,
}])

proba = model.predict_proba(match_features)[0]
p_alg = float(proba[0]) * 100
p_draw = float(proba[1]) * 100
p_arg = float(proba[2]) * 100

print(f"\n--- Algeria vs Argentina | 2026 World Cup ---")
print(f"  Algeria win : {p_alg:6.2f}%")
print(f"  Draw        : {p_draw:6.2f}%")
print(f"  Argentina   : {p_arg:6.2f}%")


# Save results

results = {
    "p_alg": round(p_alg, 2),
    "p_draw": round(p_draw, 2),
    "p_arg": round(p_arg, 2),
    "elo_alg": round(elo_alg, 0),
    "elo_arg": round(elo_arg, 0),
    "accuracy": round(acc * 100, 1),
    "log_loss": round(ll, 4),
}

with open("data/prediction_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nResults saved to data/prediction_results.json")
