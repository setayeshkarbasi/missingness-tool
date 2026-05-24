import pandas as pd
import numpy as np

def generate_synthetic_data(n=500, seed=42):
    rng = np.random.default_rng(seed)

    age = rng.integers(22, 65, size=n).astype(float)
    gender = rng.choice(["male", "female"], size=n)
    education = rng.choice(["high_school", "bachelor", "master", "phd"], size=n,
                           p=[0.2, 0.4, 0.3, 0.1])
    income = (30000 + age * 800 + rng.normal(0, 8000, size=n)).astype(float)
    depression_score = (10 + rng.normal(0, 5, size=n)).astype(float)
    lab_value = rng.normal(5.5, 1.2, size=n)

    df = pd.DataFrame({
        "age": age,
        "gender": gender,
        "education": education,
        "income": income,
        "depression_score": depression_score,
        "lab_value": lab_value
    })

    mcar_idx = rng.choice(n, size=int(n * 0.18), replace=False)
    df.loc[mcar_idx, "lab_value"] = np.nan

    mar_prob = np.where(df["gender"] == "male", 0.55, 0.08)
    mar_mask = rng.random(size=n) < mar_prob
    df.loc[mar_mask, "depression_score"] = np.nan

    income_normalized = (df["income"] - df["income"].min()) / (df["income"].max() - df["income"].min())
    mnar_prob = income_normalized * 0.7
    mnar_mask = rng.random(size=n) < mnar_prob
    df.loc[mnar_mask, "income"] = np.nan

    return df

if __name__ == "__main__":
    df = generate_synthetic_data()
    df.to_csv("data/synthetic.csv", index=False)
    print(f"Dataset shape: {df.shape}")
    print("\nMissing values per column:")
    print(df.isnull().sum())
    print("\nMissing percentages:")
    print((df.isnull().sum() / len(df) * 100).round(1))


def get_missing_indicators(df):
    indicators = {}
    for col in df.columns:
        if df[col].isnull().any():
            indicators[col] = df[col].isnull().astype(int)
    return pd.DataFrame(indicators)


def scan_missing(df):
    results = []
    for col in df.columns:
        n_missing = df[col].isnull().sum()
        pct_missing = round(n_missing / len(df) * 100, 1)
        dtype = "categorical" if df[col].dtype == "object" else "numeric"
        if pct_missing == 0:
            status = "ok"
        elif pct_missing < 10:
            status = "low"
        elif pct_missing < 30:
            status = "moderate"
        else:
            status = "high"
        results.append({
            "column": col,
            "missing_count": n_missing,
            "missing_pct": pct_missing,
            "type": dtype,
            "status": status
        })
    return pd.DataFrame(results)
