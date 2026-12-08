"""Rebuild the forecast exhibit and cross-check saved prediction errors."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
VIOLET = "#57068C"


def forecast_figure():
    results = REPO / "results" / "q3"
    nn = pd.read_parquet(results / "q3_nn_predictions.parquet")
    rbf = pd.read_parquet(results / "q3_rbf_predictions.parquet")
    baseline = pd.read_parquet(results / "q3_baseline_predictions.parquet")
    assert nn.actual.equals(rbf.actual) and nn.actual.equals(baseline.actual)
    metrics = pd.read_csv(REPO / "reports/tables/q3_metrics.csv", index_col="key")
    for key in metrics.index:
        p = next(frame[key] for frame in (baseline, nn, rbf) if key in frame)
        np.testing.assert_allclose(
            np.sqrt(((nn.actual - p) ** 2).mean()), metrics.loc[key, "RMSE ($/bbl)"]
        )
    x = (nn.index.to_period("M") + 1).to_timestamp()
    fig, ax = plt.subplots(figsize=(8.45, 2.6), layout="constrained")
    ax.axhline(0, color="#aaa", lw=0.7)
    ax.plot(
        x,
        nn.actual,
        color="#282630",
        marker="o",
        ms=2.5,
        lw=1.4,
        label="Realized change",
    )
    ax.plot(x, nn.nn_all, color=VIOLET, lw=1.6, label="Feed-forward network")
    ax.plot(x, rbf.rbf_all, color="#007F76", ls="--", lw=1.5, label="RBF network")
    ax.set_ylabel("USD per barrel")
    ax.grid(axis="y", color="#e8e6eb")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=8)
    ax.margins(x=0.01, y=0.22)
    fig.savefig(REPO / "reports/final/figures/forecast.pdf")
    plt.close(fig)


if __name__ == "__main__":
    forecast_figure()
