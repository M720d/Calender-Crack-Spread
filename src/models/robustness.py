"""Q3 · Robustness checks: do the conclusions survive a different target or more features?

Variants (each: random walk, linear, neural net, RBF net; each net tuned on 2018-2020 only):
  base               target = sum of same-contract daily changes; features = crack level, C1-C4, month dummies
  alt_target         target = change in held-contract crack level between month-ends (includes roll jump)
  extended_features  base target; adds convenience yield, regime flag and the three stock gaps vs 5-year seasonal
                     (training starts 2011 because the 5-year gaps need history)

Run:  python -m src.models.robustness      (about 1-2 minutes)
Out:  data/processed/results/q3_robustness.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models import nn_forecast, rbf_forecast
from src.models.forecast import (FEATURE_SETS, RESULTS, TARGET, RandomWalk, evaluate, load,
                                 make_linear, walk_forward)

EXTENDED = FEATURE_SETS["all"] + ["conv_yield", "regime_backwardation",
                                  "stk_cushing_vs_5y", "stk_distillate_vs_5y", "stk_gasoline_vs_5y"]
VARIANTS = {
    "base": (TARGET, FEATURE_SETS["all"]),
    "alt_target": ("target_dcrack_alt", FEATURE_SETS["all"]),
    "extended_features": (TARGET, EXTENDED),
}


def run() -> pd.DataFrame:
    df = load()
    test = df[df["split"] == "test"]
    rows = []
    for name, (target, feats) in VARIANTS.items():
        y = test[target]
        rw = walk_forward(df, ["crack_level"], RandomWalk, target)
        hidden, alpha, _ = nn_forecast.tune(df, feats, target)
        (k, w, r), _ = rbf_forecast.tune(df, feats, target)
        preds = {
            "random_walk": rw,
            "linear": walk_forward(df, feats, make_linear, target),
            "neural_net": walk_forward(df, feats, lambda: nn_forecast.SeedEnsemble(hidden, alpha), target),
            "rbf_net": walk_forward(df, feats, lambda: rbf_forecast.RBFEnsemble(k, w, r), target),
        }
        for model, p in preds.items():
            m = evaluate(y, p, rw)
            rows.append({"variant": name, "model": model, "n_features": len(feats), "n_test": m["n"],
                         "RMSE": m["RMSE"], "MAE": m["MAE"], "RMSE_vs_RW_%": m["RMSE_vs_RW_%"],
                         "DM_p_vs_RW": m["DM_p_vs_RW"]})
        print(f"[{name}] done (NN {hidden}/{alpha}; RBF k={k}, width={w}, ridge={r})")
    out = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "q3_robustness.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))
    return out


if __name__ == "__main__":
    run()
