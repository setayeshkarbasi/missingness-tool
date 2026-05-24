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



def diagnose_column(df, target_col):
    from scipy import stats

    if target_col not in df.columns:
        return {"error": f"Column '{target_col}' not found."}

    if df[target_col].isnull().sum() == 0:
        return {"error": f"Column '{target_col}' has no missing values."}

    indicator = df[target_col].isnull().astype(int)
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    other_numeric = [c for c in numeric_cols if c != target_col]

    # Test 1: correlation with numeric columns
    correlations = {}
    for col in other_numeric:
        valid = df[col].dropna()
        ind_aligned = indicator[valid.index]
        if ind_aligned.nunique() < 2:
            continue
        r, p = stats.pointbiserialr(ind_aligned, valid)
        correlations[col] = {"r": round(r, 3), "p": round(p, 4)}

    # Test 2: correlation with categorical columns
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    for col in categorical_cols:
        dummies = pd.get_dummies(df[col], drop_first=True)
        for dummy_col in dummies.columns:
            ind_aligned = indicator[dummies.index]
            r, p = stats.pointbiserialr(ind_aligned, dummies[dummy_col])
            correlations[f"{col}:{dummy_col}"] = {"r": round(r, 3), "p": round(p, 4)}

    max_r = max([abs(v["r"]) for v in correlations.values()], default=0)
    significant_cors = {k: v for k, v in correlations.items() if abs(v["r"]) > 0.1 and v["p"] < 0.05}

    # Test 3: t-test observed vs missing groups
    ttest_results = {}
    for col in other_numeric:
        group_observed = df.loc[indicator == 0, col].dropna()
        group_missing = df.loc[indicator == 1, col].dropna()
        if len(group_observed) < 5 or len(group_missing) < 5:
            continue
        t, p = stats.ttest_ind(group_observed, group_missing)
        mean_diff = round(group_missing.mean() - group_observed.mean(), 2)
        ttest_results[col] = {
            "t": round(t, 3),
            "p": round(p, 4),
            "mean_diff": mean_diff,
            "significant": p < 0.05
        }

    significant_ttests = {k: v for k, v in ttest_results.items() if v["significant"]}

    # Test 4: MNAR heuristic - missing rate in top 25% vs bottom 75%
    mnar_suspected = False
    mnar_evidence = ""
    for col in other_numeric:
        col_data = df[col].dropna()
        q75 = col_data.quantile(0.75)
        high_idx = col_data[col_data > q75].index
        low_idx = col_data[col_data <= q75].index
        high_miss = indicator[high_idx].mean()
        low_miss = indicator[low_idx].mean()
        if low_miss > 0 and high_miss > low_miss * 1.3 and high_miss > 0.25:
            mnar_suspected = True
            mnar_evidence = f"Missing rate in top 25% of {col}: {round(high_miss*100,1)}% vs bottom 75%: {round(low_miss*100,1)}%"
            break

    missing_pct = round(indicator.mean() * 100, 1)

    # Verdict
    if len(significant_cors) > 0:
        verdict = "MAR"
        top = max(significant_cors, key=lambda k: abs(significant_cors[k]["r"]))
        explanation = (
            f"{target_col} appears to be Missing At Random. "
            f"Missingness correlates significantly with '{top}' (r={significant_cors[top]['r']}). "
            f"The pattern is explainable by observed variables."
        )
        recommendation = "Multiple imputation or model-based methods. Condition on correlated variables."
        risk = "moderate"

    elif mnar_suspected:
        verdict = "MNAR"
        explanation = (
            f"{target_col} is suspected to be Missing Not At Random. "
            f"{mnar_evidence}. "
            f"Missingness appears concentrated at high values — likely self-selective."
        )
        recommendation = "No standard imputation fully solves MNAR. Report the limitation. Consider sensitivity analysis."
        risk = "high"

    elif max_r < 0.1 and len(significant_ttests) == 0 and missing_pct > 30:
        verdict = "MNAR (suspected)"
        explanation = (
            f"{target_col} has {missing_pct}% missing values but no correlation with observed variables. "
            f"High missingness with no detectable pattern often indicates the missing values depend on themselves — classic MNAR. "
            f"This cannot be confirmed from the data alone."
        )
        recommendation = "Treat with caution. Avoid listwise deletion. Consider sensitivity analysis or external benchmarks."
        risk = "high"

    elif max_r < 0.1 and len(significant_ttests) == 0:
        verdict = "MCAR"
        explanation = (
            f"{target_col} appears to be Missing Completely At Random. "
            f"No significant correlation found between missingness and other variables. "
            f"Listwise or pairwise deletion is safe here."
        )
        recommendation = "Listwise deletion or mean/median imputation. Low bias risk."
        risk = "low"

    else:
        verdict = "MNAR"
        explanation = (
            f"{target_col} may be Missing Not At Random. "
            f"The missing value likely depends on itself."
        )
        recommendation = "No standard imputation fully solves MNAR. Report the limitation."
        risk = "high"

    return {
        "column": target_col,
        "missing_pct": missing_pct,
        "verdict": verdict,
        "risk": risk,
        "explanation": explanation,
        "recommendation": recommendation,
        "correlations": correlations,
        "significant_correlations": significant_cors,
        "ttest_results": ttest_results,
    }


def apply_imputation(df, target_col, method):
    df_copy = df.copy()
    col = df_copy[target_col]

    if method == "listwise":
        df_copy = df_copy.dropna(subset=[target_col])
    elif method == "mean":
        df_copy[target_col] = col.fillna(col.mean())
    elif method == "median":
        df_copy[target_col] = col.fillna(col.median())
    elif method == "mode":
        df_copy[target_col] = col.fillna(col.mode()[0])

    return df_copy


def compare_stats(df, target_col, method):
    original = df[target_col].dropna()
    imputed_df = apply_imputation(df, target_col, method)
    imputed = imputed_df[target_col].dropna()

    return {
        "method": method,
        "original_mean": round(original.mean(), 3),
        "imputed_mean": round(imputed.mean(), 3),
        "original_std": round(original.std(), 3),
        "imputed_std": round(imputed.std(), 3),
        "original_min": round(original.min(), 3),
        "imputed_min": round(imputed.min(), 3),
        "original_max": round(original.max(), 3),
        "imputed_max": round(imputed.max(), 3),
        "original_n": len(original),
        "imputed_n": len(imputed),
    }
