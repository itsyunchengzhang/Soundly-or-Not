# Data card: Soundly or Not? (UIUC CS 441 final project, Fall 2026)

The data are private health and calendar records of the two authors and are **not published**.
This card describes them; the code in this repository rebuilds the dataset from an export.

## Summary

| Item | Description |
|---|---|
| Task | Forecast tonight's main sleep at 22:00 local time: total sleep time, fall-asleep time, wake-up time, number of awakenings |
| Unit | One row = one (participant, night) |
| Participants | 2 (the authors), referred to as P01 and P02 |
| Sources | Apple Health export ("Export All Health Data") of each participant; Apple Calendar `.ics` export of P01 |
| Period | P01: 2023-12-09 to 2026-08-15; P02: 2026-06-20 to 2026-11-26 |
| Available nights | 1,082 (P01: 963; P02: 119) |
| Inputs | 79 numeric features per night, all known at 22:00 |
| Not an ML dataset | Collected by us from our own devices; no benchmark or third-party ML dataset is used |

## Collection

Both participants wore an Apple Watch in everyday life, including at night; the watch and the iPhone recorded
the data automatically. No manual annotation was needed.

- **Apple Health export.** One XML file per participant (P01: about 1.6 million records of 13 types kept; P02: about
  200,000). Record types: sleep stages, heart rate, heart-rate variability, resting and walking heart rate, steps,
  active energy, exercise time, time in daylight, respiratory rate, blood oxygen, sleeping wrist temperature, and workouts.
- **Calendar.** P01's `.ics` calendars: 1,767 event occurrences after expanding recurring events, removing
  canceled events and merging duplicates across calendars. An event contributes its start and end time and a
  yes/no exam flag; **event titles are not used as features**. P02 has no calendar; those inputs are marked missing.

## Labels

Computed from Apple Watch sleep-stage records only (third-party apps, iPhone records and "in bed" records are removed).

| Label | Definition |
|---|---|
| Main sleep | Asleep segments separated by at most 90 min are merged into a session; sessions need at least 120 min asleep; the session with the most sleep of each noon-to-noon day is the main sleep |
| `tst_min` | Minutes asleep inside the main sleep |
| `onset_min` | Start of the first asleep segment, in minutes after local noon |
| `offset_min` | End of the last asleep segment, in minutes after local noon |
| `n_awake_all` | Number of awake bouts inside the main sleep |

A night is excluded if the participant was already asleep at 22:00, if the main sleep started after 08:00, or if
less than 60% of the sleep period has stage data. The awakening label is marked invalid when this coverage is below
80%, the night has no stage detail (core, deep or REM), or it has no awake record.

## Features (79)

Every input is known at 22:00 on the evening the night begins. A Health record is used only if it ended before
22:00 and, when the export stores a write time, reached the phone before 22:00; steps are counted minute by minute
until 21:59; the calendar is used as exported. A leakage test in `features.py` recomputes the 22:00 inputs of 25
random nights per participant with all later raw records deleted and requires identical values.

Times of day are in minutes after local noon (00:30 = 750) unless marked as hours; "this morning's wake-up" is
the end of last night's main sleep (07:00 if unknown). Heart, energy, exercise, daylight and physiology inputs
come from the Apple Watch; steps and workouts also from the iPhone. `steps` and `exercise_min` are 0, not missing,
when the watch recorded heart rate that day but no steps or exercise; other missing values stay missing.

**Last night and today (7)**

| Feature | Meaning |
|---|---|
| `prev_tst` | total sleep time last night (min) |
| `prev_onset` | fall-asleep time last night |
| `prev_offset` | wake-up time this morning |
| `prev_awake` | number of awakenings last night |
| `hours_awake` | hours from this morning's wake-up to 22:00 |
| `nap_min` | minutes asleep in naps since this morning's wake-up |
| `nap_n` | number of naps since this morning's wake-up |

**Sleep habits (12)** (over the 7 or 28 days before today; days without a recorded night are skipped)

| Feature | Meaning |
|---|---|
| `tst_7_med`, `tst_7_std` | median and standard deviation of total sleep time, last 7 days |
| `onset_7_med`, `onset_7_std` | median and standard deviation of fall-asleep time, last 7 days |
| `offset_7_med`, `offset_7_std` | median and standard deviation of wake-up time, last 7 days |
| `awake_7_mean` | mean number of awakenings, last 7 days |
| `n_nights_7` | number of recorded nights in the last 7 days |
| `tst_28_med` | median total sleep time, last 28 days |
| `onset_28_med` | median fall-asleep time, last 28 days |
| `offset_28_med` | median wake-up time, last 28 days |
| `sleep_debt` | `tst_7_med` minus last night's total sleep time |

**Recent trends (8)**

| Feature | Meaning |
|---|---|
| `tst_ewma`, `onset_ewma`, `offset_ewma`, `awake_ewma` | weighted average of each label over the last 14 nights (weight halves every 3 nights back) |
| `tst_same_wd`, `onset_same_wd`, `offset_same_wd`, `awake_same_wd` | each label on the same weekday one week earlier |

**Activity today (8)** (from this morning's wake-up to 22:00)

| Feature | Meaning |
|---|---|
| `steps` | steps (counted once when the watch and the phone both recorded them) |
| `energy_kcal` | active energy (kcal) |
| `exercise_min` | Apple exercise minutes |
| `daylight_min` | minutes in daylight |
| `workout_n` | number of workouts |
| `workout_min` | total workout duration (min) |
| `min_since_workout` | minutes from the end of the last workout to 22:00 |
| `evening_workout` | 1 if the last workout ended after 18:00 |

**Heart (13)**

| Feature | Meaning |
|---|---|
| `hr_1h_med`, `hr_1h_std` | median and standard deviation of heart rate, 21:00 to 22:00 |
| `hr_3h_med`, `hr_3h_std` | median and standard deviation of heart rate, 19:00 to 22:00 |
| `hr_day_med` | median heart rate since this morning's wake-up |
| `hr_day_p05` | 5th percentile of heart rate since this morning's wake-up |
| `sdnn_day_mean` | mean heart-rate variability (SDNN, ms) since this morning's wake-up |
| `sdnn_day_n` | number of heart-rate-variability readings since this morning's wake-up |
| `sdnn_last` | latest heart-rate-variability reading in the last 24 hours |
| `sdnn_last_age_h` | hours since that reading |
| `sdnn_rel_28` | `sdnn_day_mean` divided by its median over the previous 28 days |
| `rhr_prev` | latest resting heart rate (last 72 hours) |
| `rhr_trend_7` | `rhr_prev` minus its median over the previous 7 days |

Heart-rate variability uses the about-one-minute spot readings only (window of at most 70 s).

**Last night's physiology (3)**

| Feature | Meaning |
|---|---|
| `resp_prev` | median respiratory rate during last night's main sleep |
| `spo2_prev` | median blood oxygen during last night's main sleep |
| `wrist_temp_dev` | last night's mean sleeping wrist temperature minus its median over the previous 30 days |

**Calendar (8)** (event times only; titles are not features)

| Feature | Meaning |
|---|---|
| `cal_n_today` | number of events starting today |
| `cal_last_end_h` | end of today's last event (hours after midnight) |
| `cal_n_tomorrow` | number of events starting tomorrow |
| `cal_first_tomorrow_h` | start of tomorrow's first event at or after 05:00 (hours after midnight) |
| `cal_exam_48h` | 1 if an exam is in the next 48 hours |
| `wake_gap_h` | hours between the usual wake-up time (`offset_7_med`) and tomorrow's first event |
| `window_h` | hours between the usual fall-asleep time (`onset_7_med`) and tomorrow's first event |
| `prev_wake_gap_h` | hours between this morning's wake-up time and tomorrow's first event |

**Similar nights (13)** ("similar" = one of the last 5 nights, within 120 days, whose next morning looked like
tomorrow: a first event before noon within 20 minutes of tomorrow's, or, if tomorrow has no morning event, no
morning event and the same day type, i.e. the next day is a weekday or a weekend day)

| Feature | Meaning |
|---|---|
| `an_tst`, `an_onset`, `an_offset`, `an_awake` | median of each label over the similar nights |
| `an_n` | number of similar nights found (0 to 5) |
| `an_days` | days since the most recent similar night |
| `an_offset_sd` | standard deviation of wake-up time over the similar nights |
| `dt_tst`, `dt_onset`, `dt_offset` | median of each label over the last 5 nights of the same day type |
| `lead_hist` | median time between waking up and the first morning event, last 10 such nights (hours) |
| `lead_last` | the same for the most recent such night |
| `cal_wake_pred` | tomorrow's first morning event minus `lead_hist`: the wake-up time this suggests |

**Missing-data flags (7)** (1 = missing)

| Feature | Meaning |
|---|---|
| `prev_night_missing` | no recorded sleep last night |
| `wake_imputed` | this morning's wake-up time unknown, 07:00 used instead |
| `hr_missing` | fewer than 10 heart-rate readings since this morning's wake-up |
| `sdnn_missing` | no heart-rate-variability reading since this morning's wake-up |
| `daylight_missing` | no time-in-daylight record since this morning's wake-up |
| `physio_missing` | no respiratory rate for last night |
| `cal_missing` | no calendar for this day |

## Splits

Chronological within each participant (70 / 15 / 15%).

| | Train | Validation | Test |
|---|---|---|---|
| P01 | 675 (2023-12-09 to 2025-10-29) | 144 (2025-10-30 to 2026-03-23) | 144 (2026-03-24 to 2026-08-15) |
| P02 | 83 (2026-06-20 to 2026-09-10) | 17 (2026-09-11 to 2026-09-27) | 19 (2026-09-28 to 2026-11-26) |
| Total | 758 | 161 | 163 |

## Privacy

Raw exports, intermediate files and per-night predictions stay on the authors' computers. The repository contains
code, averaged results, the parameters of the app's built-in model with the medians, means and spreads of its
inputs (no per-night records), and a synthetic demo week for the app (made-up nights, not from either participant).
