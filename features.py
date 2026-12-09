"""The 79 inputs known at 22:00 for every usable night, plus the train / validation / test split.

Stages:
  calendar  expand .ics files into event occurrences (recurring events with their exceptions,
            canceled events dropped, events duplicated across calendars merged)
  daily     per calendar day: what is known at 22:00 (activity, heart, last night's physiology,
            today's and tomorrow's calendar). A Health record is used only if it ENDED before 22:00 local
            time and, when the export stores a write time, was WRITTEN before 22:00. Steps are counted
            minute by minute until 21:59. The calendar is used as exported.
  nights    per target night: sleep history, rolling baselines, schedule features, similar nights
  checks    leakage test: for 25 random nights per person, recompute that day's 22:00 inputs with every
            later raw record deleted -> identical values

Usage:  python features.py WORK_DIR P01 [P02 ...] [--calendar P01 path/to/ics_dir 2024-08-01]
Reads WORK_DIR/<pid>/ from data.py, writes WORK_DIR/features.parquet (private).
"""
import datetime as dt
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ["tst_min", "onset_min", "offset_min", "n_awake_all"]
SHORT = {"tst_min": "tst", "onset_min": "onset", "offset_min": "offset", "n_awake_all": "awake"}
H, MINUTE = 3600 * 10**9, 60 * 10**9
SDNN_MAX_WINDOW_S = 70       # keep the ~60 s spot measurements only; newer watchOS adds 2-5 min background windows
EXAM_RE = re.compile(r"exam|midterm|final|quiz|test\b|考试|期中|期末|测验", re.I)   # exam flag only; titles are not features

# chronological 70 / 15 / 15 split per person: first night of validation, first night of test, last night used
SPLIT = {"P01": ("2025-10-30", "2026-03-24", "2026-08-15"),
         "P02": ("2026-09-11", "2026-09-28", "2026-11-26")}

GROUPS = {
    "last night and today": ["prev_tst", "prev_onset", "prev_offset", "prev_awake", "hours_awake", "nap_min", "nap_n"],
    "sleep habits": ["tst_7_med", "tst_7_std", "onset_7_med", "onset_7_std", "offset_7_med", "offset_7_std", "awake_7_mean",
                     "n_nights_7", "tst_28_med", "onset_28_med", "offset_28_med", "sleep_debt"],
    "recent trends": ["tst_ewma", "tst_same_wd", "onset_ewma", "onset_same_wd", "offset_ewma", "offset_same_wd",
                      "awake_ewma", "awake_same_wd"],
    "activity today": ["steps", "energy_kcal", "exercise_min", "daylight_min", "workout_n", "workout_min",
                       "min_since_workout", "evening_workout"],
    "heart": ["hr_1h_med", "hr_1h_std", "hr_3h_med", "hr_3h_std", "hr_day_p05", "hr_day_med", "sdnn_day_mean", "sdnn_day_n",
              "sdnn_last", "sdnn_last_age_h", "sdnn_rel_28", "rhr_prev", "rhr_trend_7"],
    "last night's physiology": ["resp_prev", "spo2_prev", "wrist_temp_dev"],
    "calendar": ["cal_n_today", "cal_last_end_h", "cal_n_tomorrow", "cal_first_tomorrow_h", "cal_exam_48h",
                 "wake_gap_h", "window_h", "prev_wake_gap_h"],
    "similar nights": ["an_tst", "an_onset", "an_offset", "an_awake", "an_n", "an_days", "an_offset_sd", "lead_hist",
                       "lead_last", "dt_offset", "dt_onset", "dt_tst", "cal_wake_pred"],
    "missing-data flags": ["prev_night_missing", "wake_imputed", "daylight_missing", "hr_missing", "sdnn_missing",
                           "physio_missing", "cal_missing"],
}
# column order used by the models (fixed, so that results are reproducible)
FEATURES = ["prev_tst", "prev_onset", "prev_offset", "prev_awake", "tst_7_med", "tst_7_std", "onset_7_med", "onset_7_std",
            "offset_7_med", "offset_7_std", "awake_7_mean", "n_nights_7", "tst_28_med", "onset_28_med", "offset_28_med",
            "sleep_debt", "hours_awake", "nap_min", "nap_n", "prev_night_missing", "wake_imputed", "steps", "energy_kcal",
            "exercise_min", "daylight_min", "workout_n", "workout_min", "min_since_workout", "evening_workout",
            "daylight_missing", "hr_1h_med", "hr_1h_std", "hr_3h_med", "hr_3h_std", "hr_day_p05", "hr_day_med",
            "sdnn_day_mean", "sdnn_day_n", "sdnn_last", "sdnn_last_age_h", "sdnn_rel_28", "rhr_prev", "rhr_trend_7",
            "hr_missing", "sdnn_missing", "resp_prev", "spo2_prev", "wrist_temp_dev", "physio_missing", "cal_n_today",
            "cal_last_end_h", "cal_n_tomorrow", "cal_first_tomorrow_h", "cal_exam_48h", "cal_missing", "wake_gap_h",
            "window_h", "prev_wake_gap_h", "tst_ewma", "tst_same_wd", "onset_ewma", "onset_same_wd", "offset_ewma",
            "offset_same_wd", "awake_ewma", "awake_same_wd", "an_tst", "an_onset", "an_offset", "an_awake", "an_n",
            "an_days", "an_offset_sd", "lead_hist", "lead_last", "dt_offset", "dt_onset", "dt_tst", "cal_wake_pred"]
assert sorted(FEATURES) == sorted(c for g in GROUPS.values() for c in g) and len(FEATURES) == 79


# ---- calendar -----------------------------------------------------------------------------
def expand_calendar(ics_dir, out):
    import icalendar
    import recurring_ical_events
    rows = []
    for path in sorted(Path(ics_dir).glob("*.ics")):
        cal = icalendar.Calendar.from_ical(path.read_bytes())
        for ev in recurring_ical_events.of(cal).between(dt.datetime(2023, 1, 1), dt.datetime(2027, 6, 30)):
            if str(ev.get("STATUS", "")).upper() == "CANCELLED":
                continue
            s = ev.get("DTSTART").dt
            e = ev.get("DTEND").dt if ev.get("DTEND") else None
            r = {"calendar": path.stem, "is_exam": path.stem.lower() == "exams" or bool(EXAM_RE.search(str(ev.get("SUMMARY", ""))))}
            if isinstance(s, dt.datetime):
                r.update(all_day=False, start=pd.Timestamp(s), date=None)
                r["end"] = pd.Timestamp(e) if isinstance(e, dt.datetime) else r["start"]
            else:
                r.update(all_day=True, start=None, end=None, date=pd.Timestamp(s).date(), title=str(ev.get("SUMMARY", "")))
            rows.append(r)
    ev = pd.DataFrame(rows)
    timed = ev[~ev["all_day"]].copy()
    utc = lambda t: t.tz_convert("UTC") if t.tzinfo else t.tz_localize("UTC")
    timed["start_utc"], timed["end_utc"] = timed["start"].map(utc), timed["end"].map(utc)
    timed = timed.sort_values(["start_utc", "calendar"]).drop_duplicates(["start_utc", "end_utc"])
    allday = ev[ev["all_day"]].drop_duplicates(["date", "title"])           # all-day events: merged by date and title
    pd.concat([timed[["is_exam", "all_day", "start_utc", "end_utc"]], allday[["is_exam", "all_day", "date"]]], ignore_index=True) \
        .assign(date=lambda d: d["date"].astype(str).replace({"None": None, "nan": None})) \
        .to_parquet(out / "calendar_events.parquet", index=False)
    print(f"  calendar: {len(ev)} occurrences -> {len(timed)} timed events, {len(allday)} all-day")


# ---- daily --------------------------------------------------------------------------------
def ns(s):
    return s.values.astype("datetime64[ns]").astype(np.int64)


class Stream:
    """samples of one type sorted by end time, with the time they were written"""

    def __init__(self, df=None):
        if df is None:
            df = pd.DataFrame({"end": pd.Series([], dtype="datetime64[ns, UTC]"), "creation": pd.Series([], dtype="datetime64[ns, UTC]"),
                               "value_num": pd.Series([], dtype=float)})
        df = df.sort_values("end")
        self.end, self.cre, self.val = ns(df["end"]), ns(df["creation"]), df["value_num"].to_numpy(float)

    def win(self, lo, hi, avail):
        i0, i1 = np.searchsorted(self.end, [lo, hi], side="left")
        ok = self.cre[i0:i1] <= avail
        return self.val[i0:i1][ok], self.end[i0:i1][ok]


def stat(v, f, min_n=1):
    return float(f(v)) if len(v) >= min_n else np.nan


def local_ts(d, h, m, tz):
    return pd.Timestamp(f"{d} {h:02d}:{m:02d}").tz_localize(tz, nonexistent="shift_forward", ambiguous=False).value


def daily(out, cal_start=None, cut_ns=None, only_days=None):
    """one row per calendar day d with everything known at d 22:00. cut_ns / only_days: leakage test."""
    rec = pd.read_parquet(out / "records.parquet")
    rec = rec[rec["source_kind"] == "watch"]
    hrv = rec["type"] == "HeartRateVariabilitySDNN"
    rec = rec[~hrv | ((rec["end"] - rec["start"]).dt.total_seconds() <= SDNN_MAX_WINDOW_S)]
    steps = pd.read_parquet(out / "steps_minute.parquet")
    wk = pd.read_parquet(out / "workouts.parquet")
    wk = wk[wk["source_kind"] != "third_party"].sort_values("end")
    sess = pd.read_parquet(out / "sessions_all.parquet")
    if cut_ns is not None:
        cut = pd.Timestamp(cut_ns, tz="UTC")
        rec = rec[(rec["end"] <= cut) & (rec["creation"] <= cut)]
        steps = steps[steps["minute_utc"] + pd.Timedelta(minutes=1) <= cut]
        wk, sess = wk[wk["end"] <= cut], sess[sess["offset"] <= cut]
    S = defaultdict(Stream, {t: Stream(g) for t, g in rec.groupby("type", observed=True)})
    st_min, st_val = ns(steps["minute_utc"]), steps["steps"].to_numpy(float)
    wk_start, wk_end, wk_dur = ns(wk["start"]), ns(wk["end"]), wk["duration_min"].to_numpy(float)
    naps = sess[~sess["is_main"]]
    nap_on, nap_off, nap_tst = ns(naps["onset"]), ns(naps["offset"]), naps["tst_min"].to_numpy(float)
    main = sess[sess["is_main"]].set_index("night_date")
    tzd = pd.read_parquet(out / "tz_daily.parquet").set_index("date")
    has_cal = cal_start is not None
    if has_cal:
        cal = pd.read_parquet(out / "calendar_events.parquet")
        timed = cal[~cal["all_day"]].sort_values("start_utc")
        c_start, c_end, c_exam = ns(timed["start_utc"]), ns(timed["end_utc"]), timed["is_exam"].to_numpy()
        exam_days = set(pd.to_datetime(cal.loc[cal["all_day"] & cal["is_exam"], "date"]).dt.date)
        cal_start = pd.Timestamp(cal_start).date()

    rows = []
    for d in tzd.index:
        if only_days is not None and d not in only_days:
            continue
        tz = tzd.at[d, "tz"]
        cutoff, midnight = local_ts(d, 22, 0, tz), local_ts(d, 0, 0, tz)
        prev_d = d - pd.Timedelta(days=1)
        prev = main.loc[prev_d] if prev_d in main.index else None
        f = {"date": d, "cutoff_ns": cutoff}
        used = [midnight]                                   # latest input time, checked against the cutoff
        if prev is not None and midnight - 6 * H < prev["offset"].value < cutoff - H:
            wake, f["wake_imputed"] = prev["offset"].value, 0
        else:
            wake, f["wake_imputed"] = local_ts(d, 7, 0, tz), 1
        f["hours_awake"] = (cutoff - wake) / H
        # heart
        hr_day, e = S["HeartRate"].win(wake, cutoff, cutoff); used.append(e.max(initial=0))
        hr1, _ = S["HeartRate"].win(cutoff - H, cutoff, cutoff)
        hr3, _ = S["HeartRate"].win(cutoff - 3 * H, cutoff, cutoff)
        f["hr_1h_med"], f["hr_1h_std"] = stat(hr1, np.median, 3), stat(hr1, np.std, 3)
        f["hr_3h_med"], f["hr_3h_std"] = stat(hr3, np.median, 3), stat(hr3, np.std, 3)
        f["hr_day_p05"], f["hr_day_med"] = stat(hr_day, lambda v: np.percentile(v, 5), 10), stat(hr_day, np.median, 10)
        f["hr_missing"] = int(len(hr_day) < 10)
        sd, e = S["HeartRateVariabilitySDNN"].win(wake, cutoff, cutoff); used.append(e.max(initial=0))
        f["sdnn_day_mean"], f["sdnn_day_n"] = stat(sd, np.mean), len(sd)
        sd24, e24 = S["HeartRateVariabilitySDNN"].win(cutoff - 24 * H, cutoff, cutoff)
        f["sdnn_last"] = sd24[-1] if len(sd24) else np.nan
        f["sdnn_last_age_h"] = (cutoff - e24[-1]) / H if len(sd24) else np.nan
        f["sdnn_missing"] = int(len(sd) == 0)
        rhr, e = S["RestingHeartRate"].win(cutoff - 72 * H, cutoff, cutoff); used.append(e.max(initial=0))
        f["rhr_prev"] = rhr[-1] if len(rhr) else np.nan
        # activity since waking up
        j0, j1 = np.searchsorted(st_min, [wake, cutoff - MINUTE], side="left")
        f["steps"] = st_val[j0:j1].sum() if j1 > j0 else (0.0 if not f["hr_missing"] else np.nan)
        if j1 > j0:
            used.append(st_min[j1 - 1] + MINUTE)
        en, e = S["ActiveEnergyBurned"].win(wake, cutoff, cutoff); used.append(e.max(initial=0))
        f["energy_kcal"] = en.sum() if len(en) else np.nan
        ex, e = S["AppleExerciseTime"].win(wake, cutoff, cutoff); used.append(e.max(initial=0))
        f["exercise_min"] = ex.sum() if len(ex) else (0.0 if not f["hr_missing"] else np.nan)
        dl, e = S["TimeInDaylight"].win(wake, cutoff, cutoff); used.append(e.max(initial=0))
        f["daylight_min"], f["daylight_missing"] = (dl.sum() if len(dl) else np.nan), int(len(dl) == 0)
        k0, k1 = np.searchsorted(wk_end, [wake, cutoff], side="left")
        sel = wk_start[k0:k1] >= wake - H
        f["workout_n"], f["workout_min"] = int(sel.sum()), float(wk_dur[k0:k1][sel].sum())
        last_end = wk_end[k0:k1][sel].max(initial=0)
        f["min_since_workout"] = (cutoff - last_end) / MINUTE if f["workout_n"] else np.nan
        f["evening_workout"] = int(f["workout_n"] > 0 and last_end >= local_ts(d, 18, 0, tz))
        used.append(last_end)
        m = (nap_on >= wake) & (nap_off <= cutoff)
        f["nap_min"], f["nap_n"] = float(nap_tst[m].sum()), int(m.sum())
        # last night's physiology
        if prev is not None:
            on, off = prev["onset"].value, prev["offset"].value
            rr, e = S["RespiratoryRate"].win(on, off, cutoff); used.append(e.max(initial=0))
            sp, e = S["OxygenSaturation"].win(on, off, cutoff); used.append(e.max(initial=0))
            wt, e = S["AppleSleepingWristTemperature"].win(on, min(off + 3 * H, cutoff), cutoff); used.append(e.max(initial=0))
            f["resp_prev"], f["spo2_prev"], f["wrist_temp_prev"] = stat(rr, np.median), stat(sp, np.median), stat(wt, np.mean)
        else:
            f["resp_prev"] = f["spo2_prev"] = f["wrist_temp_prev"] = np.nan
        f["physio_missing"] = int(np.isnan(f["resp_prev"]))
        # calendar: today and tomorrow; tomorrow's first event counts from 05:00 on
        if has_cal and d >= cal_start:
            mid1, mid2 = local_ts(d + pd.Timedelta(days=1), 0, 0, tz), local_ts(d + pd.Timedelta(days=2), 0, 0, tz)
            a0, a1, a2 = np.searchsorted(c_start, [midnight, mid1, mid2])
            f["cal_n_today"] = int(a1 - a0)
            f["cal_last_end_h"] = ((np.minimum(c_end[a0:a1], mid1).max() - midnight) / H) if a1 > a0 else np.nan
            f["cal_n_tomorrow"] = int(a2 - a1)
            sh = (c_start[a1:a2] - mid1) / H
            f["cal_first_tomorrow_h"] = sh[sh >= 5][0] if (sh >= 5).any() else np.nan
            b0, b1 = np.searchsorted(c_start, [cutoff, cutoff + 48 * H])
            f["cal_exam_48h"] = int(c_exam[b0:b1].any() or any((d + pd.Timedelta(days=k)) in exam_days for k in (1, 2)))
            f["cal_missing"] = 0
        else:
            for c in ("cal_n_today", "cal_last_end_h", "cal_n_tomorrow", "cal_first_tomorrow_h", "cal_exam_48h"):
                f[c] = np.nan
            f["cal_missing"] = 1
        f["max_input_ns"] = int(max(used))
        rows.append(f)
    return pd.DataFrame(rows)


# ---- nights -------------------------------------------------------------------------------
def past(s, window, func):
    """func over the `window` days strictly before each day"""
    return getattr(s.shift(1).rolling(window, min_periods=1), func)()


def similar_nights(lab, first, n_max=5, lookback=120, tol_h=0.34):
    """median outcome of the last <= 5 nights (<= 120 days back) whose next morning looked like tomorrow:
    a first event within 20 min of tomorrow's, or, without a morning event, the same day type (weekday / weekend)."""
    morning = np.where(np.isnan(first) | (first >= 12), np.nan, first)
    wkend = ((pd.DatetimeIndex(lab.index).day_of_week + 1) % 7) >= 5
    Y = {s: lab[c].to_numpy(float) for c, s in SHORT.items()}
    lead = morning - (Y["offset"] / 60 - 12)                 # how long before the event the person woke up
    N = len(lab)
    out = {k: np.full(N, np.nan) for k in ("an_tst", "an_onset", "an_offset", "an_awake", "an_days", "an_offset_sd",
                                          "lead_hist", "lead_last", "dt_offset", "dt_onset", "dt_tst")}
    out["an_n"] = np.zeros(N)
    for i in range(N):
        idx = np.arange(max(0, i - lookback), i)
        ok = idx[~np.isnan(Y["offset"][idx])]
        if not len(ok):
            continue
        sim = ok[np.abs(morning[ok] - morning[i]) <= tol_h] if not np.isnan(morning[i]) else ok[np.isnan(morning[ok]) & (wkend[ok] == wkend[i])]
        sim = sim[-n_max:]
        if len(sim):
            for s in ("tst", "onset", "offset", "awake"):
                out[f"an_{s}"][i] = np.nanmedian(Y[s][sim]) if (~np.isnan(Y[s][sim])).any() else np.nan
            out["an_n"][i], out["an_days"][i] = len(sim), i - sim[-1]
            out["an_offset_sd"][i] = np.std(Y["offset"][sim]) if len(sim) > 1 else np.nan
        same_type = ok[wkend[ok] == wkend[i]][-n_max:]
        if len(same_type):
            out["dt_offset"][i], out["dt_onset"][i], out["dt_tst"][i] = (np.median(Y[s][same_type]) for s in ("offset", "onset", "tst"))
        le = ok[~np.isnan(lead[ok])][-10:]
        if len(le):
            out["lead_hist"][i], out["lead_last"][i] = np.median(lead[le]), lead[le[-1]]
    A = pd.DataFrame(out, index=lab.index)
    A["cal_wake_pred"] = (morning - A["lead_hist"] + 12) * 60      # event time minus usual lead, minutes after noon
    return A


def nights(pid, out, day):
    n = pd.read_parquet(out / "nights.parquet")
    day = day.assign(date=pd.to_datetime(day["date"])).set_index("date").asfreq("D")
    n["date"] = pd.to_datetime(n["night_date"])
    n["n_awake_all"] = n["n_awake_all"].where(n["valid_awake"])
    lab = n.set_index("date")[TARGETS].reindex(day.index)          # every main sleep, also excluded nights
    h = pd.DataFrame(index=day.index)
    h["prev_tst"], h["prev_onset"], h["prev_offset"], h["prev_awake"] = (lab[t].shift(1) for t in TARGETS)
    for t in ("tst", "onset", "offset"):
        c = f"{t}_min"
        h[f"{t}_7_med"], h[f"{t}_7_std"], h[f"{t}_28_med"] = past(lab[c], 7, "median"), past(lab[c], 7, "std"), past(lab[c], 28, "median")
    h["awake_7_mean"] = past(lab["n_awake_all"], 7, "mean")
    h["n_nights_7"] = past(lab["tst_min"].notna().astype(float), 7, "sum")
    h["sleep_debt"] = h["tst_7_med"] - h["prev_tst"]
    h["prev_night_missing"] = h["prev_tst"].isna().astype(int)
    w = 0.5 ** (np.arange(14)[::-1] / 3.0)                          # last 14 nights, half-life 3 nights
    for t, s in SHORT.items():
        v = np.stack([lab[t].shift(14 - k).to_numpy(np.float32) for k in range(14)], 1)
        m = ~np.isnan(v)
        h[f"{s}_ewma"] = np.where(m.any(1), np.nansum(np.where(m, v, 0) * w, 1) / np.maximum((m * w).sum(1), 1e-9), np.nan)
        h[f"{s}_same_wd"] = v[:, 7]                                 # same weekday last week
    h["sdnn_rel_28"] = day["sdnn_day_mean"] / past(day["sdnn_day_mean"], 28, "median")
    h["rhr_trend_7"] = day["rhr_prev"] - past(day["rhr_prev"], 7, "median")
    h["wrist_temp_dev"] = day["wrist_temp_prev"] - past(day["wrist_temp_prev"], 30, "median")
    first = day["cal_first_tomorrow_h"]
    h["wake_gap_h"] = first - (h["offset_7_med"] / 60 - 12)        # room between habitual wake-up and tomorrow's event
    h["window_h"] = first - (h["onset_7_med"] / 60 - 12)
    h["prev_wake_gap_h"] = first - (h["prev_offset"] / 60 - 12)
    for t in TARGETS:                                               # Baseline 1: median of the last 7 nights (else 14)
        h[f"base_{t}"] = past(lab[t], 7, "median").fillna(past(lab[t], 14, "median"))
    X = day.join(h).join(similar_nights(lab, first.to_numpy(float)))

    first_val, first_test, last = (pd.Timestamp(x) for x in SPLIT[pid])
    tgt = n[n["valid_timing"] & (n["date"] <= last)].set_index("date")
    df = tgt[["participant", "night_date"]].join(X[FEATURES + [f"base_{t}" for t in TARGETS] + ["cutoff_ns", "max_input_ns"]])
    df["split"] = np.select([tgt.index < first_val, tgt.index < first_test], ["train", "val"], "test")
    for t in TARGETS:
        df[t] = tgt[t]
    off = n.set_index("date")["offset"].reindex(day.index).shift(1).reindex(df.index)
    assert (np.array([o.value if pd.notna(o) else -1 for o in off]) < df["cutoff_ns"].to_numpy()).all(), "history night ends after 22:00"
    assert (df["max_input_ns"] <= df["cutoff_ns"]).all(), "an input is later than 22:00"
    return df.reset_index(drop=True)


# ---- checks -------------------------------------------------------------------------------
def leakage_test(pid, out, day, df, cal_start, k=25):
    """delete every raw record after a night's 22:00, recompute that day, require identical values"""
    full = day.set_index("date")
    rng = np.random.default_rng(1)
    bad = []
    for _, r in df.iloc[rng.choice(len(df), min(k, len(df)), replace=False)].iterrows():
        d = r["night_date"]
        tr = daily(out, cal_start, cut_ns=int(r["cutoff_ns"]), only_days={d}).set_index("date")
        a, b = full.loc[d].astype(float).to_numpy(), tr.loc[d, full.columns].astype(float).to_numpy()
        if not np.allclose(np.nan_to_num(a, nan=-1e12), np.nan_to_num(b, nan=-1e12)):
            bad.append(d)
    print(f"  leakage test on {k} nights: {'PASS' if not bad else 'FAIL ' + str(bad)}")
    assert not bad


def main(argv):
    work, args = Path(argv[0]), argv[1:]
    cal = {}
    if "--calendar" in args:
        i = args.index("--calendar")
        cal[args[i + 1]] = (args[i + 2], args[i + 3])
        args = args[:i] + args[i + 4:]
    frames = []
    for pid in args:
        out = work / pid
        start = None
        if pid in cal:
            expand_calendar(cal[pid][0], out)
            start = cal[pid][1]
        day = daily(out, start)
        df = nights(pid, out, day)
        leakage_test(pid, out, day, df, start)
        frames.append(df)
        print(f"{pid}: {len(df)} nights", df["split"].value_counts().to_dict())
    F = pd.concat(frames, ignore_index=True)
    F.drop(columns=["cutoff_ns", "max_input_ns"]).to_parquet(work / "features.parquet", index=False)
    print(f"saved {len(F)} nights x {len(FEATURES)} inputs -> {work / 'features.parquet'}")


if __name__ == "__main__":
    main(sys.argv[1:])
