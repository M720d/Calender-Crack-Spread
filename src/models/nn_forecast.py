"""Q3 · Neural-network forecast of the next-month 3:2:1 crack change.

Small regularised feed-forward net (sklearn MLPRegressor), benchmarked against the random
walk and the linear baselines from forecast.py, with the calendar-spread ablation.

Run:  python -m src.models.nn_forecast
Out:  data/processed/results/q3_nn_grid.csv         validation grid (2018-2020)
      data/processed/results/q3_nn_metrics.csv      test metrics, all models
      data/processed/results/q3_nn_predictions.parquet
      data/processed/results/q3_live_forecast.csv   forecast for the valuation date

Protocol
  1. Tune on 2018-2020 only: fit on targets ending <= 2017-12-31, score on targets in
     2018-2020, pick the (hidden layers, weight decay) with the lowest RMSE. The test
     period (2021 -> Mar 2024) is never used for tuning.
  2. Test: same yearly-refit, expanding-window walk-forward as forecast.py, using the
     configuration chosen in step 1.
  3. Each "model" is an average of N_SEEDS nets with different random starts, because a
     single small net on ~170 rows is very seed-dependent.
  4. Ablation: tune and run the net a second time without the calendar spread
     (feature set "no_cal"), each with its own tuning.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.forecast import (FEATURE_SETS, RESULTS, TARGET, RandomWalk, diebold_mariano,
                                 evaluate, load, make_linear, walk_forward)
from src.transform.panels import PROCESSED

warnings.filterwarnings("ignore", category=ConvergenceWarning)

HIDDEN_GRID = [(8,), (16,), (16, 8)]            # config/data_sources.yaml -> q3_forecast.neural_net
ALPHA_GRID = [1e-4, 1e-3, 1e-2]                 # weight decay (L2)
N_SEEDS = 10
TUNE_TRAIN_END = pd.Timestamp("2017-12-31")
TUNE_VAL = (pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31"))


class SeedEnsemble:
    """Average of N_SEEDS small MLPs (features and target standardised on the training window)."""

    def __init__(self, hidden=(8,), alpha=1e-3, n_seeds=N_SEEDS):
        self.hidden, self.alpha, self.n_seeds = hidden, alpha, n_seeds

    def fit(self, X, y):
        self.models_ = []
        for seed in range(self.n_seeds):
            net = MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha, activation="relu",
                               solver="adam", learning_rate_init=1e-3, max_iter=2000,
                               early_stopping=True, validation_fraction=0.15,
                               n_iter_no_change=20, random_state=seed)
            m = TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(), net),
                                           transformer=StandardScaler())
            self.models_.append(m.fit(X, y))
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models_], axis=0)


def tune(df: pd.DataFrame, features: list[str], target: str = TARGET) -> tuple[tuple, float, pd.DataFrame]:
    tr = df[df["target_month_end"] <= TUNE_TRAIN_END].dropna(subset=features + [target])
    va = df[(df["target_month_end"] >= TUNE_VAL[0]) & (df["target_month_end"] <= TUNE_VAL[1])]
    rows = []
    for hidden, alpha in itertools.product(HIDDEN_GRID, ALPHA_GRID):
        pred = SeedEnsemble(hidden, alpha).fit(tr[features].to_numpy(), tr[target].to_numpy()) \
                                            .predict(va[features].to_numpy())
        e = va[target].to_numpy() - pred
        rows.append({"features": "", "hidden": str(hidden), "alpha": alpha,
                     "val_RMSE": float(np.sqrt(np.mean(e**2))),
                     "val_RMSE_rw": float(np.sqrt(np.mean(va[target].to_numpy() ** 2))),
                     "n_val": len(va)})
    grid = pd.DataFrame(rows)
    best = grid.loc[grid["val_RMSE"].idxmin()]
    return eval(best["hidden"]), float(best["alpha"]), grid


def run() -> pd.DataFrame:
    df = load()
    test = df[df["split"] == "test"]
    y = test[TARGET]

    grids, chosen, preds = [], {}, {}
    preds["random_walk"] = walk_forward(df, ["crack_level"], RandomWalk)
    preds["linear_all"] = walk_forward(df, FEATURE_SETS["all"], make_linear)
    preds["linear_no_cal"] = walk_forward(df, FEATURE_SETS["no_cal"], make_linear)
    for name in ("all", "no_cal"):
        feats = FEATURE_SETS[name]
        hidden, alpha, grid = tune(df, feats)
        grid["features"] = name
        grids.append(grid)
        chosen[name] = (hidden, alpha)
        print(f"[{name}] tuned on 2018-2020 -> hidden={hidden}, alpha={alpha}")
        preds[f"nn_{name}"] = walk_forward(df, feats, lambda h=hidden, a=alpha: SeedEnsemble(h, a))

    grid_all = pd.concat(grids, ignore_index=True)
    rows = {k: evaluate(y, p, preds["random_walk"]) for k, p in preds.items()}
    rows["random_walk"]["dir_acc"] = np.nan
    metrics = pd.DataFrame(rows).T
    # ablation: does adding the calendar spread help the SAME model type?
    dm_nn, p_nn = diebold_mariano((y - preds["nn_all"]).to_numpy(), (y - preds["nn_no_cal"]).to_numpy())
    dm_lin, p_lin = diebold_mariano((y - preds["linear_all"]).to_numpy(), (y - preds["linear_no_cal"]).to_numpy())

    RESULTS.mkdir(parents=True, exist_ok=True)
    grid_all.to_csv(RESULTS / "q3_nn_grid.csv", index=False)
    metrics.to_csv(RESULTS / "q3_nn_metrics.csv")
    pd.DataFrame(preds).assign(actual=y).to_parquet(RESULTS / "q3_nn_predictions.parquet")

    # ---- live forecast for the valuation date: fit on every row with a known target
    live = pd.read_parquet(PROCESSED / "monthly_live.parquet")
    live_rows = {}
    for name in ("all", "no_cal"):
        feats = FEATURE_SETS[name]
        hidden, alpha = chosen[name]
        nn = SeedEnsemble(hidden, alpha).fit(df[feats].to_numpy(), df[TARGET].to_numpy())
        lin = make_linear().fit(df[feats].to_numpy(), df[TARGET].to_numpy())
        live_rows[f"nn_{name}"] = float(nn.predict(live[feats].to_numpy())[0])
        live_rows[f"linear_{name}"] = float(lin.predict(live[feats].to_numpy())[0])
    live_rows["random_walk"] = 0.0
    pd.Series(live_rows, name="forecast_dcrack_next_month").to_csv(RESULTS / "q3_live_forecast.csv")

    pd.set_option("display.width", 200)
    print("\nValidation grid (2018-2020, RMSE $/bbl; random walk on same months shown):")
    print(grid_all.round(3).to_string(index=False))
    print(f"\nTest metrics, {len(y)} months:")
    print(metrics.round(3).to_string())
    print(f"\nAblation (DM, squared error; negative => 'with calendar spread' is better):")
    print(f"  NN     with vs without cal spread: DM={dm_nn:.2f}, p={p_nn:.3f}")
    print(f"  Linear with vs without cal spread: DM={dm_lin:.2f}, p={p_lin:.3f}")
    print("\nLive forecast of next-month crack change ($/bbl):")
    print(pd.Series(live_rows).round(2).to_string())
    return metrics


if __name__ == "__main__":
    run()
