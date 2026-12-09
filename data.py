"""From an Apple Health export to one row per night with the four sleep labels.

Stages (one participant per call):
  1. parse     stream export.xml once, keep the record types we need
  2. sleep     keep Apple Watch sleep-stage records only, drop duplicates and overlaps
  3. steps     de-duplicate step counts across devices, minute by minute
  4. sessions  merge sleep segments into sessions, pick the main sleep of each night, compute the labels
  5. quality   exclude nights we cannot use, mark unreliable awakening labels
  6. plot      hypnograms of random and flagged nights, to check the session rules by eye

Labels of a main sleep (times in minutes after local noon of the night's date, so 00:30 -> 750):
  tst_min      total sleep time        onset_min   first asleep time
  offset_min   last asleep time        n_awake_all awake bouts strictly inside the session

Usage:  python data.py WORK_DIR P01 path/to/export.xml
Outputs go to WORK_DIR/P01/ (private health data: keep WORK_DIR outside the repository).
"""
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

# ---- settings ----------------------------------------------------------------------------
GAP_MIN = 90                # asleep segments at most 90 min apart belong to one session
MIN_ASLEEP_MIN = 120        # a session needs at least 120 min asleep
AWAKE_MERGE_MIN = 1         # awake records touching within 1 min form one bout
CUTOFF_MIN = 600            # 22:00 = 600 min after noon: asleep before this -> no forecast possible
LATEST_ONSET_MIN = 1200     # 08:00 next day: a later "night" is daytime sleep
MIN_COVERAGE_NIGHT = 0.6    # share of the sleep period with stage data, else the night is excluded
MIN_COVERAGE_AWAKE = 0.8    # below this the awakening label is unreliable

WANTED = {f"HKQuantityTypeIdentifier{t}" for t in (
    "HeartRate", "HeartRateVariabilitySDNN", "HeartRateVariabilityRMSSD", "RestingHeartRate", "WalkingHeartRateAverage", "StepCount", "ActiveEnergyBurned",
    "AppleExerciseTime", "RespiratoryRate", "OxygenSaturation", "AppleSleepingWristTemperature", "TimeInDaylight")}
WANTED.add("HKCategoryTypeIdentifierSleepAnalysis")
STAGES = {"AsleepCore": "core", "AsleepDeep": "deep", "AsleepREM": "rem", "AsleepUnspecified": "asleep", "Awake": "awake"}
ASLEEP = {"core", "deep", "rem", "asleep"}


# ---- 1. parse -----------------------------------------------------------------------------
def short_type(t):
    for p in ("HKQuantityTypeIdentifier", "HKCategoryTypeIdentifier"):
        if t.startswith(p):
            return t[len(p):]
    return t


def device_model(dev):
    m = re.search(r"model:([^,>]+)", dev or "")
    return m.group(1).strip() if m else None


def parse(xml_path, out):
    """Records are tagged by device kind (watch / iphone / third_party) instead of the source name.
    Records without a device attribute (e.g. Watch sleep) take the kind their source has elsewhere."""
    from lxml import etree
    rows, workouts, src_models = defaultdict(list), [], defaultdict(Counter)
    for _, el in etree.iterparse(str(xml_path), events=("end",), tag=("Record", "Workout"), huge_tree=True):
        parent = el.getparent()
        top = parent.getparent() is None                     # direct child of <HealthData>
        if el.tag == "Record" and top and el.get("type") in WANTED:
            src, model = el.get("sourceName"), device_model(el.get("device"))
            if model:
                src_models[src][model] += 1
            tz = next((md.get("value") for md in el.iterfind("MetadataEntry") if md.get("key") == "HKTimeZone"), None)
            for k, v in (("type", short_type(el.get("type"))), ("source", src), ("start", el.get("startDate")),
                         ("end", el.get("endDate")), ("creation", el.get("creationDate")), ("value", el.get("value")), ("tz", tz)):
                rows[k].append(v)
        elif el.tag == "Workout" and top:
            workouts.append({"source": el.get("sourceName"), "start": el.get("startDate"), "end": el.get("endDate"),
                             "duration_min": float(el.get("duration") or "nan")})
        if top:
            el.clear()
            while el.getprevious() is not None:
                del parent[0]

    def kind_of(src):
        m = src_models.get(src)
        top_model = m.most_common(1)[0][0] if m else ""
        return "watch" if "Watch" in top_model else "iphone" if "iPhone" in top_model else "third_party"

    df = pd.DataFrame(rows)
    alias, per_kind = {}, Counter()
    for src in df["source"].value_counts().index:
        k = kind_of(src)
        per_kind[k] += 1
        alias[src] = (k, f"{k}_{per_kind[k]}")
    df["source_kind"] = df["source"].map(lambda s: alias[s][0])
    df["source_alias"] = df["source"].map(lambda s: alias[s][1])
    df = df.drop(columns=["source"])
    for c in ("start", "end", "creation"):
        df[c] = pd.to_datetime(df[c], format="%Y-%m-%d %H:%M:%S %z", utc=True)
    df["value_num"] = pd.to_numeric(df["value"], errors="coerce")
    df["value_cat"] = df["value"].where(df["value_num"].isna())
    df = df.drop(columns=["value"])
    for c in ("type", "source_kind", "source_alias", "tz", "value_cat"):
        df[c] = df[c].astype("category")
    w = pd.DataFrame(workouts)
    w["source_kind"] = w["source"].map(lambda s: alias[s][0] if s in alias else kind_of(s))
    w = w.drop(columns=["source"])
    for c in ("start", "end"):
        w[c] = pd.to_datetime(w[c], format="%Y-%m-%d %H:%M:%S %z", utc=True)
    df.to_parquet(out / "records.parquet", index=False)
    w.to_parquet(out / "workouts.parquet", index=False)
    print(f"  kept {len(df):,} records, {len(w):,} workouts")


# ---- 2. sleep records ---------------------------------------------------------------------
def clean_sleep(out):
    df = pd.read_parquet(out / "records.parquet")
    s = df[(df["type"] == "SleepAnalysis") & (df["source_kind"] == "watch")].copy()
    s["v"] = s["value_cat"].astype(str).str.replace("HKCategoryValueSleepAnalysis", "", regex=False)
    s = s[s["v"].isin(STAGES)].drop_duplicates(["start", "end", "v"])
    s = s.sort_values(["start", "end"]).reset_index(drop=True)
    s = s[~(s["start"] < s["end"].cummax().shift())]           # overlapping records would count sleep twice
    pd.DataFrame({"start": s["start"], "end": s["end"], "stage": s["v"].map(STAGES),
                  "tz": s["tz"].astype(str).replace({"None": None, "nan": None})}).reset_index(drop=True) \
        .to_parquet(out / "sleep_watch.parquet", index=False)
    print(f"  {len(s):,} Watch sleep-stage records")


# ---- 3. steps -----------------------------------------------------------------------------
def dedup_steps(out):
    """Watch and iPhone both count the same walk. Spread each sample over the clock minutes it covers,
    take the max within a device kind, and per minute use the Watch value if the Watch covered that
    minute, otherwise the iPhone value. Third-party sources are ignored."""
    df = pd.read_parquet(out / "records.parquet")
    st = df[(df["type"] == "StepCount") & df["source_kind"].isin(["watch", "iphone"])]
    start = st["start"].values.astype("datetime64[s]").astype(np.int64)
    end = np.maximum(st["end"].values.astype("datetime64[s]").astype(np.int64), start + 1)
    m0 = start // 60
    nmin = (end - 1) // 60 - m0 + 1
    idx = np.repeat(np.arange(len(st)), nmin)
    minute = m0[idx] + np.arange(len(idx)) - np.repeat(np.cumsum(nmin) - nmin, nmin)
    frac = (np.minimum(end[idx], minute * 60 + 60) - np.maximum(start[idx], minute * 60)) / (end[idx] - start[idx])
    m = pd.DataFrame({"minute": minute, "kind": st["source_kind"].astype(str).values[idx],
                      "alias": st["source_alias"].astype(str).values[idx], "steps": st["value_num"].values[idx] * frac})
    per_kind = m.groupby(["minute", "kind", "alias"], sort=False)["steps"].sum() \
        .groupby(level=["minute", "kind"]).max().unstack("kind")
    for k in ("watch", "iphone"):
        if k not in per_kind:
            per_kind[k] = np.nan
    res = pd.DataFrame({"minute_utc": pd.to_datetime(per_kind.index.values * 60, unit="s", utc=True),
                        "steps": per_kind["watch"].where(per_kind["watch"].notna(), per_kind["iphone"]).values}) \
        .sort_values("minute_utc").reset_index(drop=True)
    res.to_parquet(out / "steps_minute.parquet", index=False)
    print(f"  steps: {m['steps'].sum():,.0f} summed naively -> {res['steps'].sum():,.0f} after de-duplication")


# ---- 4. sessions and labels ---------------------------------------------------------------
def union_minutes(df, key):
    prev_end = df.groupby(key)["end"].transform(lambda e: e.cummax().shift())
    eff_start = df["start"].where(prev_end.isna() | (df["start"] > prev_end), prev_end)
    return ((df["end"] - eff_start).dt.total_seconds().clip(lower=0) / 60).groupby(df[key]).sum()


def build_sessions(out):
    """night_date = local date of (onset - 12 h); main sleep = the session with the most sleep that night."""
    s = pd.read_parquet(out / "sleep_watch.parquet")
    a = s[s["stage"].isin(ASLEEP)].sort_values(["start", "end"]).reset_index(drop=True)
    gap = (a["start"] - a["end"].cummax().shift()).dt.total_seconds() / 60
    a["sid"] = (gap.isna() | (gap > GAP_MIN)).cumsum()
    sess = a.groupby("sid").agg(onset=("start", "min"), offset=("end", "max"), tz=("tz", "first"))
    sess["tst_min"] = union_minutes(a, "sid")
    a["min"] = (a["end"] - a["start"]).dt.total_seconds() / 60
    stage_min = a.pivot_table(index="sid", columns="stage", values="min", aggfunc="sum").fillna(0)
    for st in ASLEEP:
        sess[f"{st}_min"] = stage_min[st] if st in stage_min else 0.0
    local = [t.tz_convert(z) for t, z in zip(sess["onset"], sess["tz"])]
    sess["night_date"] = [(t - pd.Timedelta(hours=12)).date() for t in local]
    cand = sess[sess["tst_min"] >= MIN_ASLEEP_MIN]
    main_sid = cand.sort_values("tst_min").groupby("night_date").tail(1).index
    sess["is_main"] = sess.index.isin(main_sid)
    other = cand[~cand.index.isin(main_sid)].groupby("night_date").size()
    sess.reset_index().to_parquet(out / "sessions_all.parquet", index=False)

    n = sess.loc[main_sid].sort_values("onset").reset_index()
    n["n_other_sessions"] = n["night_date"].map(other).fillna(0).astype(int)
    n["spt_min"] = (n["offset"] - n["onset"]).dt.total_seconds() / 60
    # awake bouts inside each main sleep; a bout counts only if sleep resumes after it
    aw = s[s["stage"] == "awake"].sort_values("start")
    j = pd.merge_asof(aw, n[["sid", "onset", "offset"]].sort_values("onset"), left_on="start", right_on="onset", direction="backward")
    j = j[j["sid"].notna() & (j["start"] < j["offset"])].copy()
    j["start"], j["end"] = j[["start", "onset"]].max(axis=1), j[["end", "offset"]].min(axis=1)
    j = j[j["end"] > j["start"]].sort_values(["sid", "start"])
    prev_end = j.groupby("sid")["end"].transform(lambda e: e.cummax().shift())
    j["bout"] = (prev_end.isna() | (j["start"] > prev_end + pd.Timedelta(minutes=AWAKE_MERGE_MIN))).groupby(j["sid"]).cumsum()
    bouts = j.groupby(["sid", "bout"]).agg(start=("start", "min"), end=("end", "max"))
    bouts["min"] = (bouts["end"] - bouts["start"]).dt.total_seconds() / 60
    bouts = bouts.join(n.set_index("sid")[["offset"]], on="sid")
    n["n_awake_all"] = n["sid"].map(bouts[bouts["end"] < bouts["offset"]].groupby(level="sid").size()).fillna(0).astype(int)
    n["waso_min"] = n["sid"].map(bouts.groupby(level="sid")["min"].sum()).fillna(0.0)
    n["n_awake_records"] = n["sid"].map(j.groupby("sid").size()).fillna(0).astype(int)
    n["coverage"] = ((n["tst_min"] + n["waso_min"]) / n["spt_min"]).clip(upper=1)
    n["has_stages"] = (n["core_min"] + n["deep_min"] + n["rem_min"]) > 0
    noon = pd.Series([pd.Timestamp(f"{d} 12:00").tz_localize(z).tz_convert("UTC") for d, z in zip(n["night_date"], n["tz"])], index=n.index)
    n["onset_min"] = (n["onset"] - noon).dt.total_seconds() / 60
    n["offset_min"] = (n["offset"] - noon).dt.total_seconds() / 60

    # time zone of every calendar day (day D uses the time zone of night D, gaps forward-filled)
    days = pd.date_range(n["night_date"].min(), n["night_date"].max(), freq="D").date
    tzd = pd.DataFrame({"date": days})
    tzd["tz"] = tzd["date"].map(n.set_index("night_date")["tz"]).ffill()
    tzd.to_parquet(out / "tz_daily.parquet", index=False)
    return n


# ---- 5. quality ---------------------------------------------------------------------------
def quality(n, pid, out):
    n = n.sort_values("night_date").reset_index(drop=True)
    n.insert(0, "participant", pid)
    reason = pd.Series(None, index=n.index, dtype=object)
    for cond, name in [(n["coverage"] < MIN_COVERAGE_NIGHT, "poor_coverage"), (n["onset_min"] > LATEST_ONSET_MIN, "daytime_sleep"),
                       (n["onset_min"] < CUTOFF_MIN, "asleep_before_22")]:
        reason = reason.mask(cond, name)                        # if several rules match, the last one names the reason
    n["exclude_reason"] = reason
    n["valid_timing"] = reason.isna()
    n["valid_awake"] = n["valid_timing"] & (n["coverage"] >= MIN_COVERAGE_AWAKE) & n["has_stages"] & (n["n_awake_records"] > 0)
    n["tz_change"] = n["tz"] != n["tz"].shift()
    n.loc[0, "tz_change"] = False
    n.to_parquet(out / "nights.parquet", index=False)
    print(f"  {len(n)} main-sleep nights, {int(n['valid_timing'].sum())} usable; excluded: {n['exclude_reason'].value_counts().to_dict()}")
    return n


# ---- 6. plot ------------------------------------------------------------------------------
def plot_nights(n, out, k=20, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = {"awake": 4, "rem": 3, "core": 2, "asleep": 2, "deep": 1}
    col = {"awake": "#e4572e", "rem": "#4c9be8", "core": "#2e5aac", "asleep": "#7d7d7d", "deep": "#1b2a5c"}
    flagged = n[~n["valid_timing"] | ~n["valid_awake"] | n["tz_change"] | (n["n_other_sessions"] > 0)]
    rest = n.drop(flagged.index)
    pick = pd.concat([flagged.head(30), rest.iloc[np.random.default_rng(seed).choice(len(rest), k, replace=False)]]).sort_values("night_date")
    s = pd.read_parquet(out / "sleep_watch.parquet")
    fig, axes = plt.subplots(len(pick), 1, figsize=(11, 0.75 * len(pick) + 1), sharex=True)
    for ax, (_, r) in zip(axes, pick.iterrows()):
        noon = r["onset"] - pd.Timedelta(minutes=r["onset_min"])
        for _, x in s[(s["end"] > noon) & (s["start"] < noon + pd.Timedelta(hours=24))].iterrows():
            a, b = [(t - noon).total_seconds() / 3600 + 12 for t in (x["start"], x["end"])]
            ax.barh(y[x["stage"]], b - a, left=a, height=0.8, color=col[x["stage"]], lw=0)
        ax.axvspan(r["onset_min"] / 60 + 12, r["offset_min"] / 60 + 12, color="#ffd166", alpha=0.25, lw=0)
        ax.axvline(22, color="k", lw=0.8, ls="--")
        ax.set_yticks([])
        ax.set_ylabel(str(r["night_date"]), rotation=0, ha="right", va="center", fontsize=7)
        ax.text(1.005, 0.5, f"TST {r['tst_min']:.0f}  awakenings {r['n_awake_all']}  {r['exclude_reason'] or ''}",
                transform=ax.transAxes, fontsize=7, va="center")
    axes[-1].set_xticks(range(12, 37, 2))
    axes[-1].set_xticklabels([f"{h % 24:02d}:00" for h in range(12, 37, 2)])
    axes[0].set_title("Watch sleep stages; yellow = chosen main sleep; dashed = 22:00", fontsize=8, loc="left")
    fig.savefig(out / "check_nights.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def run(work, pid, xml):
    out = Path(work) / pid
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"{pid}: parse");   parse(xml, out)
    print(f"{pid}: sleep");   clean_sleep(out)
    print(f"{pid}: steps");   dedup_steps(out)
    print(f"{pid}: sessions and quality")
    n = quality(build_sessions(out), pid, out)
    plot_nights(n, out)
    print(f"{pid}: done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    run(*sys.argv[1:4])
