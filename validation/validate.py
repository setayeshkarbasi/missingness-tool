"""
Validation: how often does diagnose_column() name the TRUE missingness mechanism?

Method: simulate datasets where we KNOW the mechanism, run the classifier, and
compare its verdict with the truth (a confusion matrix).

Two scenarios, 200 simulated datasets each:
  A. The app's own demo generator (generate_synthetic_data): lab_value = MCAR,
     depression_score = MAR (depends on gender), income = MNAR (depends on itself).
  B. "Independent" scenario: same mechanisms, but the MNAR column is NOT
     correlated with any other column, so the self-dependence cannot leak
     into an observed variable.

Run from the repo root:  python3 validation/validate.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from diagnostics import generate_synthetic_data, diagnose_column  # noqa: E402

N_RUNS = 200


def simplify(verdict: str) -> str:
    return "MNAR" if verdict.startswith("MNAR") else verdict


def independent_scenario(n=500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(22, 65, n).astype(float),
        "gender": rng.choice(["male", "female"], n),
        "x_mcar": rng.normal(0, 1, n),
        "x_mar": rng.normal(0, 1, n),
        "x_mnar": rng.normal(0, 1, n),   # independent of everything else
    })
    df.loc[rng.random(n) < 0.18, "x_mcar"] = np.nan
    df.loc[rng.random(n) < np.where(df["gender"] == "male", 0.55, 0.08), "x_mar"] = np.nan
    z = df["x_mnar"].to_numpy()
    p = 0.7 * (z - z.min()) / (z.max() - z.min())          # higher value -> more missing
    df.loc[rng.random(n) < p, "x_mnar"] = np.nan
    return df, {"x_mcar": "MCAR", "x_mar": "MAR", "x_mnar": "MNAR"}


def demo_scenario(seed):
    df = generate_synthetic_data(n=500, seed=seed)
    return df, {"lab_value": "MCAR", "depression_score": "MAR", "income": "MNAR"}


def run(scenario):
    rows = []
    for seed in range(N_RUNS):
        df, truth = scenario(seed=seed)
        for col, true_mech in truth.items():
            pred = simplify(diagnose_column(df, col)["verdict"])
            rows.append({"true": true_mech, "predicted": pred})
    res = pd.DataFrame(rows)
    cm = pd.crosstab(res["true"], res["predicted"], normalize="index").mul(100).round(1)
    acc = (res["true"] == res["predicted"]).groupby(res["true"]).mean().mul(100).round(1)
    return cm, acc, (res["true"] == res["predicted"]).mean() * 100


if __name__ == "__main__":
    for name, scen in [("A. Demo dataset generator", demo_scenario),
                       ("B. Independent MNAR column", independent_scenario)]:
        cm, acc, overall = run(scen)
        print(f"\n=== {name} ({N_RUNS} datasets x 3 columns) ===")
        print("Rows = true mechanism, columns = verdict (% of runs):")
        print(cm.to_string())
        print("Correct per mechanism (%):", acc.to_dict())
        print(f"Overall accuracy: {overall:.1f}%")
