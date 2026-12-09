"""All experiments of the report: two baselines and our model on the validation and the test set.

  Baseline 1  7-night median: median of the nights recorded in the last 7 days (14 days if none; training median
              if there is no history at all)
  Baseline 2  KNN on the same 79 inputs; k and the weighting chosen per target on the validation set
  Ours        model.py
Protocol: fit on train -> score on validation; refit on train + validation -> predict the test set.
Metric: mean absolute error per target. Differences "ours minus baseline" get a 95% interval from a paired
moving-block bootstrap (blocks of 7 consecutive nights within a person, 5,000 resamples).
Calendar sub-groups (Table 2, Figure 1): "event tomorrow" = a calendar event starts tomorrow at or after 05:00;
"no event tomorrow" = every other night, including nights without a calendar (all P02 nights). Their nights are
not consecutive, so they are resampled night by night; the "all" row of that table is resampled the same way, so
its intervals differ slightly from significance_test.csv.

Usage:  python experiments.py WORK_DIR
Reads WORK_DIR/features.parquet; writes predictions to WORK_DIR (private) and the tables / figure to results/.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor

from features import FEATURES, TARGETS
from model import Prep, fit_predict

RESULTS = Path(__file__).parent / "results"
NAMES = {"tst_min": "TST", "onset_min": "fall-asleep", "offset_min": "wake-up", "n_awake_all": "awakenings"}
KNN_GRID = {"n_neighbors": [5, 10, 20, 40, 80, 120, 160, 240], "weights": ["uniform", "distance"]}
BLOCK, REPS = 7, 5000


def mae(p, y):
    ok = ~np.isnan(y)
    return np.abs(p[ok] - y[ok]).mean()


def median_baseline(F, Y):
    B = F[[f"base_{t}" for t in TARGETS]].to_numpy(float)
    return np.where(np.isnan(B), np.nanmedian(Y[F["split"] == "train"], 0), B)


def knn(X, Y, tr, va, trv, te):
    """per target: choose k and weighting on validation (fit on train), refit on train + validation"""
    P = {"val": np.zeros((len(va), 4)), "test": np.zeros((len(te), 4))}
    chosen = {}
    for j, t in enumerate(TARGETS):
        y = Y[:, j]
        a = tr[~np.isnan(y[tr])]
        pr = Prep().fit(X[a])
        best = None
        for k, w in itertools.product(*KNN_GRID.values()):
            pv = KNeighborsRegressor(n_neighbors=k, weights=w).fit(pr.transform(X[a]), y[a]).predict(pr.transform(X[va]))
            if best is None or mae(pv, y[va]) < best[0]:
                best = (mae(pv, y[va]), dict(n_neighbors=k, weights=w), pv)
        P["val"][:, j] = best[2]
        b = trv[~np.isnan(y[trv])]
        pr = Prep().fit(X[b])
        P["test"][:, j] = KNeighborsRegressor(**best[1]).fit(pr.transform(X[b]), y[b]).predict(pr.transform(X[te]))
        chosen[t] = best[1]
    return P, chosen


def block_idx(groups, rng):
    """moving-block resample: blocks of 7 consecutive nights, drawn within each person"""
    idx = []
    for g in groups:
        starts = rng.integers(0, max(len(g) - BLOCK, 0) + 1, int(np.ceil(len(g) / BLOCK)))
        idx.append(g[(starts[:, None] + np.arange(BLOCK)).ravel()[:len(g)]])
    return np.concatenate(idx)


def interval(d, idx):
    b = d[idx].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return {"diff": d.mean(), "ci_low": lo, "ci_high": hi, "p": min(2 * min((b <= 0).mean(), (b >= 0).mean()), 1.0)}


def figure(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    series = [("7-night median", "base", "#9aa0a6"), ("KNN", "knn", "#e8a33d"), ("Ours", "ours", "#1f5fbf")]
    groups = ["event tomorrow", "no event tomorrow"]
    labels = [f"Event\ntomorrow\n(n = {R.loc[groups[0], 'n']})", f"No event\ntomorrow\n(n = {R.loc[groups[1], 'n']})"]
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), sharey=True)
    for a, t, title in zip(ax, TARGETS[:3], ["Total sleep time", "Fall-asleep time", "Wake-up time"]):
        for k, (name, key, color) in enumerate(series):
            bs = a.bar([i + (k - 1) * 0.27 for i in range(2)], [R.loc[g, f"{t}_{key}"] for g in groups], 0.27, color=color, label=name)
            for b in bs:
                a.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.0f}", ha="center", va="bottom", fontsize=7)
        a.set_xticks([0, 1], labels)
        a.set_title(title, fontsize=9.5, loc="left")
        a.set_ylim(0, 62)
        a.tick_params(axis="x", length=0)
    ax[0].set_ylabel("Test MAE (minutes)")
    fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=3, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(RESULTS / "figure1_by_calendar.png", dpi=220)


def main(work):
    work = Path(work)
    RESULTS.mkdir(exist_ok=True)
    F = pd.read_parquet(work / "features.parquet")
    X, Y = F[FEATURES].to_numpy(float), F[TARGETS].to_numpy(float)
    first, part, split = F["cal_first_tomorrow_h"].to_numpy(float), F["participant"].to_numpy(), F["split"].to_numpy()
    tr, va, te = (np.where(split == s)[0] for s in ("train", "val", "test"))
    trv = np.sort(np.r_[tr, va])

    print("Baseline 1: 7-night median")
    base = median_baseline(F, Y)
    print("Baseline 2: KNN")
    K, chosen = knn(X, Y, tr, va, trv, te)
    print("  chosen on validation:", chosen)
    print("Ours: fit on train -> validation")
    Rv = fit_predict(X, Y, first, part, tr, va, TARGETS)
    print("Ours: fit on train + validation -> test")
    Rt = fit_predict(X, Y, first, part, trv, te, TARGETS)

    # predictions (private: one row per night)
    out = []
    for sp, rows, R, k in (("val", va, Rv, K["val"]), ("test", te, Rt, K["test"])):
        d = F.iloc[rows][["participant", "night_date", "split", "cal_first_tomorrow_h", "cal_missing"]].reset_index(drop=True)
        for j, t in enumerate(TARGETS):
            d[f"{t}_true"], d[f"{t}_base"], d[f"{t}_knn"] = Y[rows, j], base[rows, j], k[:, j]
            d[f"{t}_trees"], d[t], d[f"{t}_lo"], d[f"{t}_hi"] = R["trees"][:, j], R["final"][:, j], R["lo"][:, j], R["hi"][:, j]
        out.append(d)
    P = pd.concat(out, ignore_index=True)
    P.to_parquet(work / "predictions.parquet", index=False)

    # Table 1 and Table 3: MAE on validation and test
    rows = []
    for sp in ("val", "test"):
        d = P[P.split == sp]
        for name, suf in (("7-night median", "_base"), ("KNN", "_knn"), ("Boosted trees only", "_trees"), ("Ours", "")):
            rows.append({"set": sp, "approach": name, "nights": len(d),
                         **{NAMES[t]: mae(d[t + suf].to_numpy(float), d[t + "_true"].to_numpy(float)) for t in TARGETS}})
    T1 = pd.DataFrame(rows)
    T1.round(2).to_csv(RESULTS / "table1_table3_mae.csv", index=False)

    # ours minus each baseline on test, moving-block bootstrap
    d = P[P.split == "test"]
    rng = np.random.default_rng(0)
    sig = []
    for t in TARGETS:
        y = d[t + "_true"].to_numpy(float)
        ok = ~np.isnan(y)
        p = d["participant"].to_numpy()[ok]
        idx = np.stack([block_idx([np.where(p == q)[0] for q in np.unique(p)], rng) for _ in range(REPS)])
        e = {s: np.abs(d[t + s].to_numpy(float) - y)[ok] for s in ("", "_knn", "_base")}
        for ref, s in (("KNN", "_knn"), ("7-night median", "_base")):
            sig.append({"target": NAMES[t], "ours minus": ref, **interval(e[""] - e[s], idx)})
    S = pd.DataFrame(sig)
    S.round(3).to_csv(RESULTS / "significance_test.csv", index=False)

    # Table 2 / Figure 1: test set by tomorrow's calendar (night-level bootstrap)
    event = (d["cal_missing"] != 1) & d["cal_first_tomorrow_h"].notna()
    rng = np.random.default_rng(0)
    rows = []
    for g, x in (("event tomorrow", d[event]), ("no event tomorrow", d[~event]), ("all", d)):
        r = {"group": g, "n": len(x)}
        for t in TARGETS:
            y = x[t + "_true"].to_numpy(float)
            ok = ~np.isnan(y)
            e = {s: np.abs(x[t + suf].to_numpy(float) - y)[ok] for s, suf in (("base", "_base"), ("knn", "_knn"), ("ours", ""))}
            idx = rng.integers(0, ok.sum(), (REPS, ok.sum()))
            r.update({f"{t}_{s}": v.mean() for s, v in e.items()})
            for ref in ("base", "knn"):
                iv = interval(e["ours"] - e[ref], idx)
                r.update({f"{t}_vs_{ref}": iv["diff"], f"{t}_vs_{ref}_lo": iv["ci_low"], f"{t}_vs_{ref}_hi": iv["ci_high"]})
        rows.append(r)
    T2 = pd.DataFrame(rows).set_index("group")
    T2.round(3).to_csv(RESULTS / "table2_by_calendar.csv")
    figure(T2)

    # 80% interval coverage on test
    cov = {NAMES[t]: ((d[t + "_true"] >= d[t + "_lo"]) & (d[t + "_true"] <= d[t + "_hi"]))[d[t + "_true"].notna()].mean() for t in TARGETS}
    pd.DataFrame([cov]).round(3).to_csv(RESULTS / "interval_coverage_test.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nMAE (Table 1, Table 3)\n", T1.round(2).to_string(index=False))
    print("\nOurs minus baseline on test, 95% moving-block bootstrap\n", S.round(2).to_string(index=False))
    print("\nTest MAE by tomorrow's calendar (Table 2)\n", T2[[f"{t}_{s}" for t in TARGETS for s in ("base", "knn", "ours")]].round(2).T.to_string())
    print("\n80% interval coverage on test:", {k: round(v, 2) for k, v in cov.items()})


if __name__ == "__main__":
    main(sys.argv[1])
