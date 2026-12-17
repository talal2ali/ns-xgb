# NS-XGB

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25327644.svg)](https://doi.org/10.5281/zenodo.25327644)

NS-XGB is a two-stage XGBoost model for fraud detection in transaction data. The first stage scores transactions. The
second stage classifies each transaction from its own features and a summary of the first-stage scores of its neighbours,
which are recent earlier transactions that share an entity such as a card or a merchant.

This repository contains the method and a made-up example. It does not include the experiments, datasets or results of
the paper.

## Method

```mermaid
flowchart LR
    A[Transactions] --> B["Links to the k latest<br/>earlier transactions<br/>of each entity"]
    A --> C["Stage 1<br/>one XGBoost model<br/>per period"]
    B --> D[Neighbour scores]
    C --> D
    D --> E["Maximum, mean<br/>and count"]
    A --> F["Stage 2<br/>XGBoost"]
    E --> F
    F --> G[Fraud score]
```

Time is divided into periods, such as months or weeks. Labels arrive with a delay of `d` periods, so when period `p` is
scored only labels of periods before `p - d` are known.

1. **Links.** Each transaction is linked to the `k` latest transactions of each of its entities. Only transactions with a
   strictly earlier timestamp are linked.
2. **Stage 1.** For every cutoff `c`, an XGBoost model is fitted on all transactions of periods before `c`. The neighbours
   of a transaction in period `p` are scored by the model with cutoff `p - d`. This holds for training rows as well as for
   the rows being scored, so no neighbour score uses a label that was unknown at the time of the transaction.
3. **Summary.** The neighbour scores, in log-odds, are reduced to their maximum, their mean and their count. A
   transaction without scored neighbours gets missing values and a count of 0.
4. **Stage 2.** An XGBoost model is fitted on the original features plus the three summaries, using labelled rows only.

A neighbour from a period before `p - d` was itself among the training rows of the model that scores it.

## Installation

```bash
git clone https://github.com/talal2ali/ns-xgb.git
cd ns-xgb
pip install -e .
```

`requirements.txt` lists the exact versions the code was tested with. No GPU is needed.

## Quick start

```bash
python examples/quickstart.py
```

The example generates a made-up transaction table, hides the labels that are not known yet, and prints the scores of a few
transactions.

## Using your own data

Sort the transactions by time, then prepare:

| input | description |
|---|---|
| `X` | numeric features, one row per transaction. Missing values are allowed. Each row may only use information known at its own time |
| `y` | 1 for fraud, 0 otherwise. Labels that are not known yet can be missing |
| `time` | timestamps, not decreasing |
| `period` | integer period of each transaction, such as a month index |
| `entities` | one array of identifiers per entity. Missing identifiers get no links |

```python
from nsxgb import NSXGB

entities = {"card": df["card"], "merchant": df["merchant"]}
model = NSXGB(delay=1, k=10, seed=0)

# Score one period
model.fit(X, y, df["time"], df["month"], entities, score_period=12)
scores = model.predict(X, df["time"], df["month"], entities)

# Or refit and score several periods in turn
for month, rows, scores in model.rolling(X, y, df["time"], df["month"], entities, score_periods=range(6, 13)):
    ...
```

`predict` needs the earlier transactions as well as the ones to be scored, because they are the neighbours. It returns
log-odds by default, or probabilities with `output="probability"`.

### Settings

| setting | default | meaning |
|---|---|---|
| `delay` | 1 | label delay, in periods |
| `k` | 10 | neighbours per entity |
| `holdout` | 0.15 | share of the latest labelled rows left out of the stage-2 fit, for tuning or calibration. 0 trains on all of them |
| `min_frauds` | 50 | fewest frauds needed to fit a stage-1 model |
| `drop_duplicates` | `False` | keep a single link when two transactions share more than one entity |
| `params` | see `nsxgb/model.py` | XGBoost parameters, used by both stages |

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests compare the links with a direct search, and check that later transactions and unknown labels never affect a
score.

## Repository structure

- `nsxgb/graph.py`: links between transactions
- `nsxgb/stage1.py`: period models and neighbour scores
- `nsxgb/features.py`: summaries of the neighbour scores
- `nsxgb/model.py`: the `NSXGB` class
- `examples/`: made-up data and quick start
- `tests/`: tests

## Related work

- Z. Kou, V. R. Carvalho and W. W. Cohen,
  [Online Stacked Graphical Learning](https://wwcohen.github.io/postscript/nipsws-2007.pdf), 2007. Uses the predicted
  labels of related instances as features of a second model.
- J. Tang et al., [GADBench: Revisiting and Benchmarking Supervised Graph Anomaly Detection](https://arxiv.org/abs/2306.12251),
  NeurIPS 2023. Combines tree ensembles with aggregated neighbour features.
- M. Nayebi Kerdabadi et al.,
  [Spatio-Temporal Directed Graph Learning for Account Takeover Fraud Detection](https://arxiv.org/abs/2509.20339), 2025.
  Uses neighbour labels under a label delay, with a graph neural network.

## Citation

If you use this code, please cite it:

```bibtex
@software{abdullah_nsxgb,
  author    = {Abdullah, Talal Ali Ahmed},
  title     = {{NS-XGB}: {XGBoost} with neighbour fraud scores as features},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25327644},
  url       = {https://doi.org/10.5281/zenodo.25327644}
}
```

## Licence

[Apache License 2.0](LICENSE)
