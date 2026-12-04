"""Assignment 1 - Step 2: full analytics pipeline for Topic 21 (Beat Policing).
Covers: lifecycle/exploration, preprocessing, leakage-free pipeline,
reduction/transformation, OLAP operations, visualization and ANOVA.
Run from the repository root:  python src/analysis.py
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

SEED = 12413018
sns.set_theme(style="whitegrid")
pd.set_option("display.width", 150)

def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)

# ---------------------------------------------------------------- 1. LOAD
df = pd.read_csv("data/beat_policing.csv")
with open("data/citizen_feedback.json") as f:
    fb = pd.json_normalize(json.load(f))

# ----------------------------------------------- 2. LIFECYCLE / EXPLORATION
section("DATA EXPLORATION")
print("Shape:", df.shape)
print(df.dtypes)
print(df.describe(include="all").T)
print("\nMissing share per column:\n", df.isna().mean().round(3))
print("Duplicate rows:", df.duplicated().sum())
print("Skewness:\n", df.select_dtypes("number").skew().round(2))

section("VERACITY AUDIT")
print("Satisfaction outside 0-100:", (~df["citizen_satisfaction"].dropna().between(0, 100)).sum())
print("Negative response times:", (df["response_time_min"].dropna() < 0).sum())
print("Duplicate beat_ids:", df["beat_id"].duplicated().sum())

# ------------------------------------------------ 3. MULTI-SOURCE INTEGRATION
section("INTEGRATION (CSV + JSON)")
fb["negative"] = (fb["feedback.sentiment"] == "negative").astype(int)
fb_agg = fb.groupby("beat_id").agg(n_feedback=("channel", "size"),
                                   negative_share=("negative", "mean")).reset_index()
df = df.merge(fb_agg, on="beat_id", how="left")
df[["n_feedback", "negative_share"]] = df[["n_feedback", "negative_share"]].fillna(0)
print(df[["beat_id", "n_feedback", "negative_share"]].head())

# ----------------------------------------------------- 4. PREPROCESSING
section("OUTLIER DETECTION (response_time_min)")
r = df["response_time_min"].dropna()
z = np.abs(stats.zscore(r))
q1, q3 = r.quantile([.25, .75]); iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"Z-score > 3: {(z > 3).sum()} outliers")
print(f"Tukey fences: [{lo:.2f}, {hi:.2f}] -> {((r < lo) | (r > hi)).sum()} outliers")

section("NOISE SMOOTHING BY BINNING (equal-width, bin means)")
binned = pd.cut(df["response_time_min"], bins=10)
df["resp_smoothed"] = df.groupby(binned, observed=True)["response_time_min"].transform("mean")
print(df[["response_time_min", "resp_smoothed"]].dropna().head(8).round(2))

section("REDUNDANCY: PEARSON r AND CHI-SQUARE")
num_cols = ["population", "staff_strength", "training_hours", "community_meetings",
            "complaints", "response_time_min", "citizen_satisfaction"]
corr = df[num_cols].corr(method="pearson")
print(corr.round(2))
level = pd.qcut(df["citizen_satisfaction"], 3, labels=["Low", "Medium", "High"])
ct = pd.crosstab(df["tech_adoption"], level)
chi2, p_chi, dof, _ = stats.chi2_contingency(ct)
print(ct)
print(f"Chi-square = {chi2:.2f}, dof = {dof}, p = {p_chi:.4g}")

# --------------------------------------------- 5. LEAKAGE-FREE PIPELINE
section("LEAKAGE-FREE SCIKIT-LEARN PIPELINE")
data = df.dropna(subset=["citizen_satisfaction"])
features = ["population", "staff_strength", "training_hours", "community_meetings",
            "complaints", "response_time_min", "negative_share", "area_type", "tech_adoption"]
X, y = data[features].copy(), data["citizen_satisfaction"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)

# Winsorize using fences learned from the TRAIN split only
tr_q1, tr_q3 = Xtr["response_time_min"].quantile([.25, .75])
tr_lo, tr_hi = tr_q1 - 1.5 * (tr_q3 - tr_q1), tr_q3 + 1.5 * (tr_q3 - tr_q1)
for part in (Xtr, Xte):
    part["response_time_min"] = part["response_time_min"].clip(tr_lo, tr_hi)

num = ["population", "staff_strength", "training_hours", "community_meetings",
       "complaints", "response_time_min", "negative_share"]
cat = ["area_type", "tech_adoption"]
pre = ColumnTransformer([
    ("num", Pipeline([("impute", KNNImputer(n_neighbors=5)), ("scale", StandardScaler())]), num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
])
model = Pipeline([("pre", pre), ("reg", LinearRegression())])
model.fit(Xtr, ytr)
print(f"Train R2: {model.score(Xtr, ytr):.3f}   Test R2: {model.score(Xte, yte):.3f}")

# ------------------------------------------------ 6. REDUCTION / TRANSFORM
section("PCA")
Z = pre.fit_transform(Xtr)
pca = PCA().fit(Z)
cum = np.cumsum(pca.explained_variance_ratio_)
print("Cumulative explained variance:", cum.round(3))
print("Components needed for 90% variance:", int(np.argmax(cum >= 0.90) + 1))

section("k-MEANS BEAT PROFILES (k=3)")
km = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(Z)
prof = Xtr.assign(cluster=km.labels_).groupby("cluster")[
    ["staff_strength", "training_hours", "community_meetings", "response_time_min"]].mean()
print(prof.round(2))

section("PARAMETRIC REGRESSION (numerosity reduction) & STRATIFIED SAMPLING")
slope, intercept, r_val, p_val, _ = stats.linregress(
    data.dropna(subset=["response_time_min"])["staff_strength"],
    data.dropna(subset=["response_time_min"])["response_time_min"])
print(f"response_time = {intercept:.2f} + ({slope:.2f}) x staff_strength  (r={r_val:.2f})")
strat = df.groupby("area_type", group_keys=False).sample(frac=0.2, random_state=SEED)
print("Stratified 20% sample sizes:\n", strat["area_type"].value_counts())

section("NORMALISATION & DISCRETIZATION")
mm = MinMaxScaler().fit_transform(df[["population"]])
print("Min-max population range:", mm.min(), mm.max())
print("Decimal scaling (population/10^5) max:", (df["population"] / 1e5).max())
print("Equal-frequency satisfaction levels:\n", level.value_counts())

section("OLAP CUBE OPERATIONS")
df["district"] = (df["beat_id"] % 8) + 1
print("ROLL-UP (beat -> district):\n", df.groupby("district")["citizen_satisfaction"].mean().round(1))
print("\nDRILL-DOWN (district x area):\n",
      df.groupby(["district", "area_type"])["citizen_satisfaction"].mean().round(1).head(9))
print("\nSLICE (Urban only): mean satisfaction =",
      round(df[df.area_type == "Urban"]["citizen_satisfaction"].mean(), 1))
dice = df[(df.area_type == "Urban") & (df.tech_adoption == "High")]
print("DICE (Urban + High tech): beats =", len(dice),
      " mean satisfaction =", round(dice["citizen_satisfaction"].mean(), 1))
pivot = df.pivot_table(index="area_type", columns="tech_adoption",
                       values="citizen_satisfaction", aggfunc="mean")[["Low", "Medium", "High"]]
print("\nPIVOT (area_type x tech_adoption):\n", pivot.round(1))

# ----------------------------------------------------------- 7. ANOVA
section("ONE-WAY ANOVA: satisfaction by technology adoption")
groups = [g["citizen_satisfaction"].dropna() for _, g in df.groupby("tech_adoption")]
F, p_anova = stats.f_oneway(*groups)
print(f"F = {F:.2f}, p = {p_anova:.4g}")
print("Reject H0" if p_anova < 0.05 else "Fail to reject H0", "at alpha = 0.05")

# ------------------------------------------------ 8. VISUALIZATION
section("SAVING CHARTS")
order = ["Low", "Medium", "High"]
sat = df["citizen_satisfaction"].dropna()
xs = np.sort(sat)

def save_single(name, draw):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=200)
    draw(ax); fig.tight_layout(); fig.savefig(f"outputs/{name}.png"); plt.close(fig)

save_single("01_histogram", lambda ax: (sns.histplot(sat, kde=True, ax=ax), ax.set_title("Satisfaction distribution")))
save_single("02_ecdf", lambda ax: (ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs)), ax.set_title("ECDF of satisfaction")))
save_single("03_boxplot", lambda ax: (sns.boxplot(data=df, x="tech_adoption", y="citizen_satisfaction", order=order, ax=ax), ax.set_title(f"Satisfaction by tech adoption (ANOVA p={p_anova:.3g})")))
save_single("04_violin", lambda ax: (sns.violinplot(data=df, x="area_type", y="response_time_min", ax=ax), ax.set_title("Response time by area type")))

fig, ax = plt.subplots(2, 3, figsize=(17, 9), dpi=200)
sns.histplot(sat, kde=True, ax=ax[0, 0]); ax[0, 0].set_title("Satisfaction distribution")
ax[0, 1].plot(xs, np.arange(1, len(xs) + 1) / len(xs)); ax[0, 1].set_title("ECDF of satisfaction")
sns.boxplot(data=df, x="tech_adoption", y="citizen_satisfaction", order=order, ax=ax[0, 2])
ax[0, 2].set_title(f"ANOVA: F={F:.1f}, p={p_anova:.3g}")
sns.violinplot(data=df, x="area_type", y="response_time_min", ax=ax[1, 0]); ax[1, 0].set_title("Response time by area")
sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax[1, 1], cbar=False, annot_kws={"size": 6})
ax[1, 1].set_title("Pearson correlation"); ax[1, 1].tick_params(labelsize=6)
sns.heatmap(pivot, annot=True, fmt=".1f", cmap="Blues", ax=ax[1, 2], cbar=False)
ax[1, 2].set_title("Mean satisfaction: area x tech")
fig.suptitle("Beat Policing in India - Executive Analytics Dashboard", fontsize=16)
fig.tight_layout(); fig.savefig("outputs/dashboard_assignment1.png"); plt.close(fig)
print("Saved charts to outputs/")
