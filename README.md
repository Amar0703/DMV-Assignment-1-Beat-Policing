# Assignment 1: Transforming Beat Policing in India (Topic 21)

**Student:** Amar Kumawat | **Roll No.:** 12413018 | **Branch:** Data Science and Analytics (2024-2028)
**Course:** Data Mining and Visualization | IIIT Sonepat
**Repository:** https://github.com/YOUR-USERNAME/DMV-Assignment-1-Beat-Policing

## Problem
Identify which structural, technological and community-engagement factors explain differences in citizen
satisfaction and service delivery across police beats, and propose a citizen-centric, rights-based beat model.

## How to run
```bash
pip install -r requirements.txt
python src/generate_data.py     # creates data/beat_policing.csv and data/citizen_feedback.json (seed = 12413018)
python src/analysis.py          # prints results, saves charts to outputs/
```

## Contents
| Path | Purpose |
|---|---|
| `src/generate_data.py` | Synthetic dataset (600 beats + JSON citizen feedback) |
| `src/analysis.py` | Exploration, preprocessing, leakage-free pipeline, PCA, k-Means, OLAP, ANOVA, dashboard |
| `data/` | Generated dataset |
| `outputs/` | Charts, `dashboard_assignment1.png`, `console_output.txt` |

## Techniques covered
Lifecycle and veracity audit, imputation, Z-score and Tukey IQR outliers, binning-based smoothing,
Pearson and chi-square redundancy tests, leakage-free scikit-learn pipeline, PCA, k-Means,
stratified sampling, normalisation, discretization, OLAP (roll-up, drill-down, slice, dice, pivot),
one-way ANOVA, Tufte-style dashboard.
