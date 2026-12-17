"""Score the last month of a made-up transaction table. Runs on a CPU.

    python examples/quickstart.py
"""
import numpy as np

from make_data import make_data
from nsxgb import NSXGB

df = make_data()
month = 5                                                         # the month to score
delay = 1                                                         # labels arrive one month late
df.loc[df["month"] >= month - delay, "fraud"] = np.nan            # so these labels are not known yet

data = dict(X=df[["amount", "hour", "online"]], time=df["time"], period=df["month"],
            entities={"card": df["card"], "merchant": df["merchant"]})

model = NSXGB(delay=delay, seed=0).fit(y=df["fraud"], score_period=month, **data)
scored = df[df["month"] == month].drop(columns="fraud")
scored["score"] = model.predict(output="probability", **data)

print(f"stage-1 models for cutoffs {sorted(model.stage1_models_)}, {len(scored)} transactions scored")
print(scored.head(10).to_string(index=False))
