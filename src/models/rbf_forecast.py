"""Q3 · Radial basis function (RBF) network forecast of the next-month crack change.

The course objective names RBF networks explicitly, so this is the course-faithful
counterpart to the feed-forward net in nn_forecast.py.

Architecture: standardised inputs -> K Gaussian basis units (centres from k-means) ->
ridge-regression output layer. Width of every Gaussian = width_mult x mean distance between
centres. Same tuning (2018-2020 only), same walk-forward test, same ablation as nn_forecast.py.

Run:  python -m src.models.rbf_forecast
Out:  data/processed/results/q3_rbf_grid.csv
      data/processed/results/q3_rbf_metrics.csv
      data/processed/results/q3_rbf_predictions.parquet
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from src.models.forecast import (FEATURE_SETS, RESULTS, TARGET, diebold_mariano, evaluate, load,
                                 walk_forward, RandomWalk)
from src.models.nn_forecast import TUNE_TRAIN_END, TUNE_VAL

K_GRID = [5, 10, 20]
WIDTH_GRID = [0.5, 1.0]
RIDGE_GRID = [0.1, 1.0, 10.0]
N_SEEDS = 10          # k-means starts are random; average the networks over seeds


class _OneRBF:
    def __init__(self, k, width_mult, ridge, seed):
        self.k, self.width_mult, self.ridge, self.seed = k, width_mult, ridge, seed

    def _phi(self, Z):
        return np.exp(-cdist(Z, self.centres_, "sqeuclidean") / (2 * self.sigma_**2))

    def fit(self, X, y):
        self.sx_, self.sy_ = StandardScaler().fit(X), StandardScaler().fit(np.asarray(y).reshape(-1, 1))
        Z = self.sx_.transform(X)
        k = min(self.k, len(Z))
        self.centres_ = KMeans(n_clusters=k, n_init=10, random_state=self.seed).fit(Z).cluster_centers_
        self.sigma_ = max(self.width_mult * float(pdist(self.centres_).mean()), 1e-6)
        ys = self.sy_.transform(np.asarray(y).reshape(-1, 1)).ravel()
        self.out_ = Ridge(alpha=self.ridge).fit(self._phi(Z), ys)
        return self

    def predict(self, X):
        ys = self.out_.predict(self._phi(self.sx_.transform(X)))
        return self.sy_.inverse_transform(ys.reshape(-1, 1)).ravel()


class RBFEnsemble:
    def __init__(self, k=10, width_mult=1.0, ridge=1.0, n_seeds=N_SEEDS):
        self.k, self.width_mult, self.ridge, self.n_seeds = k, width_mult, ridge, n_seeds

    def fit(self, X, y):
        self.nets_ = [_OneRBF(self.k, self.width_mult, self.ridge, s).fit(X, y) for s in range(self.n_seeds)]
        return self

    def predict(self, X):
        return np.mean([n.predict(X) for n in self.nets_], axis=0)


def tune(df: pd.DataFrame, features: list[str], target: str = TARGET):
    tr = df[df["target_month_end"] <= TUNE_TRAIN_END].dropna(subset=features + [target])
    va = df[(df["target_month_end"] >= TUNE_VAL[0]) & (df["target_month_end"] <= TUNE_VAL[1])]
    rows = []
    for k, w, r in itertools.product(K_GRID, WIDTH_GRID, RIDGE_GRID):
        pred = RBFEnsemble(k, w, r).fit(tr[features].to_numpy(), tr[target].to_numpy()) \
                                   .predict(va[features].to_numpy())
        e = va[target].to_numpy() - pred
        rows.append({"k_centres": k, "width_mult": w, "ridge_alpha": r,
                     "val_RMSE": float(np.sqrt(np.mean(e**2))),
                     "val_RMSE_rw": float(np.sqrt(np.mean(va[target].to_numpy() ** 2))), "n_val": len(va)})
    grid = pd.DataFrame(rows)
    best = grid.loc[grid["val_RMSE"].idxmin()]
    return (int(best["k_centres"]), float(best["width_mult"]), float(best["ridge_alpha"])), grid


def run() -> pd.DataFrame:
    df = load()
    test = df[df["split"] == "test"]
    y = test[TARGET]
    rw = walk_forward(df, ["crack_level"], RandomWalk)
    preds, grids, chosen = {"random_walk": rw}, [], {}
    for name in ("all", "no_cal"):
        feats = FEATURE_SETS[name]
        (k, w, r), grid = tune(df, feats)
        grid.insert(0, "features", name)
        grids.append(grid)
        chosen[name] = (k, w, r)
        print(f"[{name}] tuned on 2018-2020 -> k={k}, width_mult={w}, ridge_alpha={r}")
        preds[f"rbf_{name}"] = walk_forward(df, feats, lambda k=k, w=w, r=r: RBFEnsemble(k, w, r))
    rows = {m: evaluate(y, p, rw) for m, p in preds.items()}
    rows["random_walk"]["dir_acc"] = np.nan
    metrics = pd.DataFrame(rows).T
    dm, p = diebold_mariano((y - preds["rbf_all"]).to_numpy(), (y - preds["rbf_no_cal"]).to_numpy())
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.concat(grids).to_csv(RESULTS / "q3_rbf_grid.csv", index=False)
    metrics.to_csv(RESULTS / "q3_rbf_metrics.csv")
    pd.DataFrame(preds).assign(actual=y).to_parquet(RESULTS / "q3_rbf_predictions.parquet")
    pd.set_option("display.width", 200)
    print("\nRBF test metrics:"); print(metrics.round(3).to_string())
    print(f"\nRBF ablation (with vs without calendar spread): DM={dm:.2f}, p={p:.3f}")
    return metrics


if __name__ == "__main__":
    run()
