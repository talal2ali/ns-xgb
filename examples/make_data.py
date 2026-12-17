"""A small made-up transaction table. It only shows the input format: it does not imitate any real or public dataset."""
import numpy as np
import pandas as pd


def make_data(n: int = 20_000, n_cards: int = 800, n_merchants: int = 150, n_days: int = 180, seed: int = 0):
    rng = np.random.default_rng(seed)
    day = np.sort(rng.uniform(0, n_days, n))
    df = pd.DataFrame({
        "time": (day * 86_400).astype(np.int64),                  # seconds since the start
        "month": (day // 30).astype(np.int64),                    # the period
        "card": rng.integers(0, n_cards, n),
        "merchant": rng.integers(0, n_merchants, n),
        "amount": rng.lognormal(3.0, 1.0, n).round(2),
        "hour": ((day % 1) * 24).astype(np.int64),
        "online": rng.integers(0, 2, n),
    })
    logit = -5.5 + 0.8 * np.log1p(df["amount"]) * df["online"] + 0.5 * (df["hour"] < 6)
    df["fraud"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    return df
