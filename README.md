# Missingness Diagnostician

**Live app: [missingness-diagnostician.streamlit.app](https://missingness-diagnostician.streamlit.app)** · Python · pandas · scipy · Plotly · Streamlit

Upload a CSV and the tool tells you how much data is missing, *why* it is probably missing (MCAR, MAR or MNAR), and what each common fix (mean, median, mode, deletion) does to your distribution.

**Validated on 1,200 simulated columns with a known mechanism:** it identifies MAR correctly in 100% of runs and MCAR in 71–81%. MNAR is the hard case; the [validation section](#validation-does-it-actually-work) shows exactly where the tool fails and why.

> "The idea of imputation is both seductive and dangerous." (Little & Rubin)

---

## Why I built it

I built this during my Data Mining course when I realized something uncomfortable:
most people (including me, until recently) handle missing data wrong.
Not because they're careless, but because the standard advice ("just fill it with the mean") hides how much damage it actually does.

This tool makes the damage visible.

## Why this matters

There are three very different reasons data goes missing:

| Type | What it means | Example |
|------|--------------|---------|
| **MCAR** | Pure chance | A lab sample destroyed in a freezer accident |
| **MAR** | Explained by another variable | Men skipping a depression survey |
| **MNAR** | The missing value hides itself | High earners not reporting their income |

Treating MNAR data with listwise deletion doesn't just lose rows.
It silently changes your conclusions.

## How it decides

For each column with missing values, `diagnostics.py` runs:

1. **Point-biserial correlation** between the missing/not-missing indicator and every other column (numeric and one-hot categorical).
2. **t-tests** comparing other variables between rows where the value is missing and rows where it is present.
3. **An MNAR heuristic:** is the missing rate much higher in the top 25% of a related variable?

Significant correlation (|r| > 0.1, p < 0.05) → **MAR**. No pattern and low missingness → **MCAR**. Otherwise → **MNAR (suspected)**.

## The feature I'm most proud of

The **before/after imputation chart**.

Switch between mean, median, mode and listwise deletion, and watch the distribution change in real time.
See the variance shrink when you use mean imputation.
See the spike appear at the center of the histogram.

That spike is the lie your model will believe if you don't catch it.

---

## Validation: does it actually work?

I tested the classifier the only honest way: simulate data where the true mechanism is **known**, run the tool, and count how often it is right. Code: [`validation/validate.py`](validation/validate.py) (200 datasets × 3 columns per scenario, n = 500 rows each).

| True mechanism | Scenario A: app's demo data | Scenario B: independent columns |
|---|---|---|
| MAR | **100%** correct | **100%** correct |
| MCAR | **71%** correct (21% called MAR) | **81%** correct |
| MNAR | **0.5%** correct (99.5% called MAR) | 81% correct* |

**What this shows:**

- **MAR detection is reliable.** When missingness depends on an observed variable, the correlation tests find it every time.
- **MNAR hides behind correlated variables.** In the demo data, income (MNAR) is correlated with age, so its self-driven missingness also shows up as a correlation with age and is labelled MAR. Statistically this is expected: MNAR cannot be confirmed from observed data alone.
- **\*The 81% MNAR score in Scenario B is partly an artefact.** The rule "no pattern + more than 30% missing → MNAR" also labels *purely random* missingness as MNAR: in a separate test, 92% of pure-MCAR columns with 35–50% missing were called MNAR. The tool cannot tell high-rate MCAR apart from MNAR, and no tool can without outside information.

### Next steps

- Replace the 30% rule with an honest verdict: **"MCAR or MNAR: cannot be distinguished from the data"** plus a recommended sensitivity analysis.
- Add **Little's MCAR test** as a formal test alongside the pairwise correlations.
- Correct for **multiple testing** (many correlations at p < 0.05 cause the ~9% false MAR alarms on random data).

---

## Run it locally

```bash
git clone https://github.com/setayeshkarbasi/missingness-tool
cd missingness-tool
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py              # the app
python3 validation/validate.py    # the validation study (~1 min)
```

---

## Background

I'm a Data Analytics graduate (Università della Campania "Luigi Vanvitelli") and an Apple Developer Academy alumna.
This project is part of a personal experiment: turning every university topic into something real and usable.

Missing data was the topic. This tool is what came out of it. My bachelor's thesis continued the topic, benchmarking five imputation methods across three datasets.

---

*Made in Naples. Fueled by curiosity and too much coffee.*
