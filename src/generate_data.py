"""Assignment 1 - Step 1: generate the synthetic beat-policing dataset.
Seeded with the university roll number so results are reproducible.
Run from the repository root:  python src/generate_data.py
"""
import json
import numpy as np
import pandas as pd

ROLL_NO = 12413018
np.random.seed(ROLL_NO)
n = 600

df = pd.DataFrame({
    "beat_id": np.arange(1, n + 1),
    "area_type": np.random.choice(["Urban", "Semi-urban", "Rural"], n, p=[.5, .3, .2]),
    "population": np.random.randint(8000, 60000, n),
    "staff_strength": np.random.randint(2, 15, n),
    "training_hours": np.random.normal(40, 12, n).clip(0),
    "tech_adoption": np.random.choice(["Low", "Medium", "High"], n, p=[.35, .4, .25]),
    "community_meetings": np.random.poisson(4, n),
    "complaints": np.random.poisson(30, n),
})
tech_effect = df["tech_adoption"].map({"Low": 0, "Medium": 5, "High": 11})
df["response_time_min"] = (22 - 0.6 * df["staff_strength"] - 0.6 * tech_effect
                           + np.random.normal(0, 3, n)).clip(3)
df["citizen_satisfaction"] = (45 + tech_effect + 0.25 * df["training_hours"]
                              + 1.2 * df["community_meetings"]
                              - 0.5 * df["response_time_min"]
                              + np.random.normal(0, 6, n)).clip(0, 100)

# Inject realistic data-quality problems (missing values, outliers, noise)
for col in ["training_hours", "response_time_min", "citizen_satisfaction"]:
    df.loc[df.sample(frac=.07, random_state=ROLL_NO).index, col] = np.nan
df.loc[df.sample(5, random_state=ROLL_NO).index, "response_time_min"] *= 6

df.to_csv("data/beat_policing.csv", index=False)

# Semi-structured (JSON) citizen feedback
tags = ["delay", "rude behaviour", "helpful", "patrol visible", "no FIR", "good follow-up"]
records = []
for b in np.random.choice(df["beat_id"], 400, replace=False):
    for _ in range(np.random.randint(1, 4)):
        records.append({
            "beat_id": int(b),
            "channel": str(np.random.choice(["app", "helpline", "meeting", "walk-in"])),
            "feedback": {
                "sentiment": str(np.random.choice(["positive", "neutral", "negative"], p=[.4, .3, .3])),
                "tags": [str(t) for t in np.random.choice(tags, np.random.randint(1, 3), replace=False)],
            },
        })
with open("data/citizen_feedback.json", "w") as f:
    json.dump(records, f, indent=2)

print("Saved data/beat_policing.csv", df.shape, "and data/citizen_feedback.json", len(records), "records")
