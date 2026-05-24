# Missingness Diagnostician

> "The idea of imputation is both seductive and dangerous." — Little & Rubin

I built this during my Data Mining course when I realized something uncomfortable:
most people (including me, until recently) handle missing data wrong.
Not because they're careless — but because the standard advice ("just fill it with the mean") hides how much damage it actually does.

This tool makes the damage visible.

---

## What it does

Upload any CSV. The tool runs statistical tests on your missing values and tells you:

- **How much** is missing per column
- **Why** it's missing — MCAR, MAR, or MNAR
- **What happens** to your data if you use the wrong fix

---

## Why this matters

There are three very different reasons data goes missing:

| Type | What it means | Example |
|------|--------------|---------|
| **MCAR** | Pure chance | A lab sample destroyed in a freezer accident |
| **MAR** | Explained by another variable | Men skipping a depression survey |
| **MNAR** | The missing value hides itself | High earners not reporting their income |

Treating MNAR data with listwise deletion doesn't just lose rows.
It silently changes your conclusions.
This tool shows you exactly how.

---

## The feature I'm most proud of

The **before/after imputation chart**.

Switch between mean, median, mode, and listwise deletion.
Watch the distribution change in real time.
See the variance shrink when you use mean imputation.
See the spike appear at the center of the histogram.

That spike is the lie your model will believe if you don't catch it.

---

## How to run it

```bash
git clone https://github.com/setayeshkarbasi/missingness-tool
cd missingness-tool
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scipy plotly streamlit
streamlit run app.py
```

Open https://missingness-diagnostician.streamlit.app — the demo dataset loads automatically.

---

## Built with

Python · pandas · scipy · plotly · Streamlit

---

## Background

I'm an E-commerce Manager studying Data Analytics at Università della Campania.
This project is part of a personal experiment: turning every university topic into something real and usable.

Missing data was the topic. This tool is what came out of it.

---

*Made in Naples. Fueled by curiosity and too much coffee.*
