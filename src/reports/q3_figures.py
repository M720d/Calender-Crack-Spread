"""Q3 report figures and tables (forecasting the next-month 3:2:1 crack change).

Run (after nn_forecast and rbf_forecast):  python -m src.reports.q3_figures
Out:  reports/figures/q3_fig1_predicted_vs_actual.png
      reports/figures/q3_fig2_rmse_by_model.png
      reports/figures/q3_fig3_ablation_calendar_spread.png
      reports/figures/q3_fig4_cumulative_advantage.png
      reports/tables/q3_metrics.csv / q3_metrics.md / q3_ablation.csv

Colours: reference palette slots 1-3 (blue, orange, aqua), validated all-pairs; random walk is
neutral gray. Texture (hatch) = model WITHOUT the calendar-spread feature, so the ablation is
never colour-only. Bars carry value labels because orange/aqua are below 3:1 contrast on white.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.models.forecast import RESULTS, diebold_mariano
from src.transform.panels import PROCESSED

ROOT = PROCESSED.parent.parent
FIG, TAB = ROOT / "reports" / "figures", ROOT / "reports" / "tables"

INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
FAMILY_COLOR = {"Random walk": "#8a8a8a", "Linear": "#257de0", "Neural net": "#f47230", "RBF net": "#00b894"}
LABEL = {"random_walk": "Random walk",
         "linear_all": "Linear", "linear_no_cal": "Linear",
         "nn_all": "Neural net", "nn_no_cal": "Neural net",
         "rbf_all": "RBF net", "rbf_no_cal": "RBF net"}
ORDER = ["random_walk", "linear_all", "linear_no_cal", "nn_all", "nn_no_cal", "rbf_all", "rbf_no_cal"]
NICE = {"random_walk": "Random walk", "linear_all": "Linear\n+ cal. spread", "linear_no_cal": "Linear\nno cal. spread",
        "nn_all": "Neural net\n+ cal. spread", "nn_no_cal": "Neural net\nno cal. spread",
        "rbf_all": "RBF net\n+ cal. spread", "rbf_no_cal": "RBF net\nno cal. spread"}
FOOT = "Out-of-sample test: next-month crack change for target months Jan 2021 - Mar 2024 (n = 39). Crack = 3:2:1, $/bbl crude."

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "hatch.linewidth": 1.0})


def _load():
    nn = pd.read_parquet(RESULTS / "q3_nn_predictions.parquet")
    rbf = pd.read_parquet(RESULTS / "q3_rbf_predictions.parquet")
    p = nn.join(rbf[["rbf_all", "rbf_no_cal"]])
    m = pd.concat([pd.read_csv(RESULTS / "q3_nn_metrics.csv", index_col=0),
                   pd.read_csv(RESULTS / "q3_rbf_metrics.csv", index_col=0).drop(index="random_walk")])
    return p, m.loc[ORDER]


def _finish(fig, ax, title, subtitle, name):
    fig.subplots_adjust(bottom=0.24)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", y=0.995)
    ax.set_title(subtitle, loc="left", fontsize=9, color=INK2, pad=8)
    fig.text(0.01, 0.01, FOOT, fontsize=7.5, color=INK2, ha="left", va="bottom")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight", facecolor=SURF)
    plt.close(fig)


def fig1(p):
    d = p.copy()
    d.index = (d.index.to_period('M') + 1).to_timestamp()        # label by the month being forecast
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.axhline(0, color=FAMILY_COLOR["Random walk"], lw=1.2, ls=(0, (4, 3)))
    ax.plot(d.index, d["actual"], color=INK, lw=1.8, marker="o", ms=3.5, label="Actual")
    for key, ls in [("nn_no_cal", "-"), ("linear_all", "-"), ("rbf_all", "-")]:
        ax.plot(d.index, d[key], color=FAMILY_COLOR[LABEL[key]], lw=1.8, ls=ls,
                label={"nn_no_cal": "Neural net (no cal. spread)", "linear_all": "Linear (+ cal. spread)",
                       "rbf_all": "RBF net (+ cal. spread)"}[key])
    ax.plot([], [], color=FAMILY_COLOR["Random walk"], lw=1.2, ls=(0, (4, 3)), label="Random walk (= 0)")
    ax.set_ylabel("Change in 3:2:1 crack over next month ($/bbl)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=8.5)
    ax.set_ylim(-9, 22)
    _finish(fig, ax, "Models forecast small moves; the actual crack swings far more",
            "Predicted vs actual monthly change in the crack, by month being forecast", "q3_fig1_predicted_vs_actual.png")


def _bars(ax, x, vals, keys, width=0.62):
    for xi, v, k in zip(x, vals, keys):
        c = FAMILY_COLOR[LABEL[k]]
        ax.bar(xi, v, width, color=c, hatch="////" if k.endswith("no_cal") else None,
               edgecolor=SURF if not k.endswith("no_cal") else SURF, linewidth=0)
        ax.text(xi, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=INK,
                bbox=dict(fc=SURF, ec="none", pad=0.8), zorder=5)


def fig2(m):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(ORDER))
    _bars(ax, x, m["RMSE"].to_numpy(), ORDER)
    rw = m.loc["random_walk", "RMSE"]
    ax.axhline(rw, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(x, [NICE[k] for k in ORDER], fontsize=8.5)
    ax.set_ylabel("Out-of-sample RMSE ($/bbl)"); ax.set_ylim(0, 7)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(handles=[Patch(fc="#ffffff", ec=INK2, label="with calendar spread"),
                       Patch(fc="#ffffff", ec=INK2, hatch="////", label="without calendar spread"),
                       plt.Line2D([], [], color=INK2, lw=1, ls=(0, (4, 3)), label=f"random-walk RMSE ({rw:.2f})")],
              frameon=False, loc="upper right", fontsize=8.5, ncol=3, bbox_to_anchor=(1.0, 1.0))
    _finish(fig, ax, "No model significantly beats the random walk out of sample",
            "RMSE of next-month crack change forecasts (lower is better)", "q3_fig2_rmse_by_model.png")


def fig3(p):
    y = p["actual"]
    fams = [("Linear", "linear"), ("Neural net", "nn"), ("RBF net", "rbf")]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    w = 0.36
    pvals = []
    for i, (fam, key) in enumerate(fams):
        for j, tag in enumerate(["all", "no_cal"]):
            e = y - p[f"{key}_{tag}"]
            v = float(np.sqrt(np.mean(e**2)))
            ax.bar(i + (j - 0.5) * w, v, w * 0.92, color=FAMILY_COLOR[fam],
                   hatch="////" if tag == "no_cal" else None, edgecolor=SURF, linewidth=0)
            ax.text(i + (j - 0.5) * w, v + 0.06, f"{v:.2f}", ha="center", fontsize=9,
                    bbox=dict(fc=SURF, ec="none", pad=0.8), zorder=5)
        dm, pv = diebold_mariano((y - p[f"{key}_all"]).to_numpy(), (y - p[f"{key}_no_cal"]).to_numpy())
        pvals.append(pv)
    rw = float(np.sqrt(np.mean(y**2)))
    ax.axhline(rw, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(range(3), [f"{f}\nDM p = {pv:.2f}" for (f, _), pv in zip(fams, pvals)])
    ax.set_ylim(0, 7.2); ax.set_xlim(-0.6, 2.6)
    ax.set_ylabel("Out-of-sample RMSE ($/bbl)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(handles=[Patch(fc="#ffffff", ec=INK2, label="with calendar spread"),
                       Patch(fc="#ffffff", ec=INK2, hatch="////", label="without calendar spread"),
                       plt.Line2D([], [], color=INK2, lw=1, ls=(0, (4, 3)), label=f"random-walk RMSE ({rw:.2f})")],
              frameon=False, loc="upper center", ncol=3, fontsize=8.5)
    _finish(fig, ax, "Adding the calendar spread does not improve accuracy",
            "Ablation: same model with vs without the C1-C4 calendar-spread feature", "q3_fig3_ablation_calendar_spread.png")


def fig4(p):
    y = p["actual"]
    d = (y**2).to_frame("rw")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    idx = (p.index.to_period('M') + 1).to_timestamp()
    ax.axhline(0, color=FAMILY_COLOR["Random walk"], lw=1.2, ls=(0, (4, 3)))
    series = [("nn_no_cal", "Neural net (no cal. spread)"), ("nn_all", "Neural net (+ cal. spread)"),
              ("linear_all", "Linear (+ cal. spread)"), ("rbf_all", "RBF net (+ cal. spread)")]
    for k, lab in series:
        adv = ((y**2) - (y - p[k])**2).cumsum()
        ls = "--" if k.endswith("no_cal") else "-"
        ax.plot(idx, adv, color=FAMILY_COLOR[LABEL[k]], lw=1.9, ls=ls, label=lab)
        ax.text(idx[-1] + pd.Timedelta(days=12), adv.iloc[-1], f"{adv.iloc[-1]:+.0f}", fontsize=8.5,
                va="center", color=INK)
    ax.set_ylabel("Cumulative squared-error\nadvantage vs random walk ($/bbl)\u00b2")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left", fontsize=8.5, ncol=2)
    ax.set_xlim(idx[0] - pd.Timedelta(days=15), idx[-1] + pd.Timedelta(days=75))
    _finish(fig, ax, "Models fall behind the random walk mainly during 2022",
            "Above zero = model ahead of the random walk; below zero = behind", "q3_fig4_cumulative_advantage.png")


def tables(m, p):
    t = m.copy()
    t.insert(0, "model", [NICE[k].replace("\n", " ") for k in t.index])
    t["dir_acc"] = t["dir_acc"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.1%}")
    t = t.rename(columns={"RMSE": "RMSE ($/bbl)", "MAE": "MAE ($/bbl)", "dir_acc": "Direction correct",
                          "RMSE_vs_RW_%": "RMSE vs RW (%)", "DM_stat_vs_RW": "DM stat vs RW", "DM_p_vs_RW": "DM p-value"})
    t = t.drop(columns="n")
    TAB.mkdir(parents=True, exist_ok=True)
    t.to_csv(TAB / "q3_metrics.csv", index_label="key")
    show = t.copy()
    for c in ["RMSE ($/bbl)", "MAE ($/bbl)", "RMSE vs RW (%)", "DM stat vs RW", "DM p-value"]:
        show[c] = show[c].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}")
    cols = list(show.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    md += ["| " + " | ".join(str(v) for v in r) + " |" for r in show.to_numpy()]
    y = p["actual"]
    md += ["", f"Test months: {len(y)}. Share of months with a rising crack (always-up direction benchmark): {(y > 0).mean():.1%}.",
           "RMSE/MAE in $/bbl of crude. DM = Diebold-Mariano (squared error, HLN-corrected); positive stat = worse than random walk."]
    (TAB / "q3_metrics.md").write_text("\n".join(md) + "\n")
    rows = []
    for fam, key in [("Linear", "linear"), ("Neural net", "nn"), ("RBF net", "rbf")]:
        ea, en = (y - p[f"{key}_all"]).to_numpy(), (y - p[f"{key}_no_cal"]).to_numpy()
        dm, pv = diebold_mariano(ea, en)
        rows.append({"model": fam, "RMSE with cal spread": np.sqrt(np.mean(ea**2)),
                     "RMSE without": np.sqrt(np.mean(en**2)), "DM stat": dm, "DM p-value": pv})
    pd.DataFrame(rows).round(3).to_csv(TAB / "q3_ablation.csv", index=False)


def run():
    p, m = _load()
    fig1(p); fig2(m); fig3(p); fig4(p); tables(m, p)
    print("figures ->", FIG); print("tables  ->", TAB)


if __name__ == "__main__":
    run()
