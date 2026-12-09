# Soundly or Not?

UIUC CS 441 (Applied Machine Learning) final project, Fall 2026.

Every evening at 22:00 the model forecasts the coming night from the user's own Apple Health and calendar
data: **total sleep time, fall-asleep time, wake-up time and the number of awakenings**, each with an 80%
prediction interval.

Our model: **boosted trees + robust linear (Huber) correction + SCSN correction**

    prediction = BT(x) + 0.5 · Huber(x) + 0.5 · SCSN(x)

SCSN (Schedule-Constrained Sleep Network) is an MLP whose output layer encodes how a morning event limits the
night: wake = softmin(natural wake, first event tomorrow − preparation time), TST = efficiency · (wake − fall-asleep time).
Both corrections are trained on out-of-fold tree predictions (10 consecutive blocks of the training nights).

## Files

| File | What it does |
|---|---|
| `data.py` | Apple Health export → one row per night with the four labels (parsing, sleep cleaning, step de-duplication, sessions, quality rules, check plot) |
| `features.py` | the 79 inputs known at 22:00, the chronological train / validation / test split, and the leakage test |
| `model.py` | our model and its hyper-parameters |
| `experiments.py` | both baselines (7-night median, KNN), our model, Tables 1–3, the bootstrap intervals and Figure 1 |
| `results/` | the tables and the figure of the report (averages only, no per-night data) |
| `ios/SoundlyOrNot/` | the iPhone app (SwiftUI) that computes the same 79 inputs on the phone and trains the same model there |
| `DATA_CARD.md` | description of the (private) data |

## Run

The health data are private and not included. With your own export:

```bash
pip install numpy pandas pyarrow scikit-learn torch lxml icalendar recurring-ical-events matplotlib
python data.py WORK P01 path/to/export.xml          # once per person
python features.py WORK P01 P02 --calendar P01 path/to/ics_folder 2024-08-01   # all participants together
python experiments.py WORK
```

`WORK` is a folder for the private intermediate files; keep it outside the repository. `--calendar` is optional
(person, folder of `.ics` files, first day the calendar is complete). The split dates are set in `features.py`
(`SPLIT`). Tested with Python 3.12, NumPy 2.5, pandas 3.1, scikit-learn 1.9 and PyTorch 2.15 on macOS (CPU).

## iPhone app

*Soundly or Not* runs the whole pipeline on the phone. It reads Apple Health and the calendar (read-only, nothing
leaves the device), computes the same 79 inputs in Swift, runs the model at 22:00 and can train a model of its
own on the phone. The screenshots below use the synthetic demo week.

| Start | Tonight | Review | A past night | Model |
|:---:|:---:|:---:|:---:|:---:|
| <img src="docs/screenshots/onboarding.png" width="160" alt="Start screen"> | <img src="docs/screenshots/tonight.png" width="160" alt="Tonight's forecast"> | <img src="docs/screenshots/review.png" width="160" alt="Review of the last 7 nights"> | <img src="docs/screenshots/night.png" width="160" alt="A past night compared with its forecast"> | <img src="docs/screenshots/model.png" width="160" alt="Model and on-device training"> |

- **Start**: choose a data source: Apple Health and the calendar, or the demo week.
- **Tonight**: before 22:00 a countdown and the day's inputs so far; from 22:00 the forecast of total sleep time,
  fall-asleep time, wake-up time and awakenings, each with its 80% range, and the inputs it was made from.
- **Review**: the last 7 nights at a glance, then night by night.
- **A past night**: the recorded night next to the forecast made at 22:00 that evening, how far off each value
  was, and how far off the 7-night median baseline was.
- **Model**: the model in use, and training on this iPhone (from scratch, or continuing the built-in model),
  checked on the most recent nights it did not see.

### Build and run

Open `ios/SoundlyOrNot/SoundlyOrNot.xcodeproj` in Xcode 26 (the app needs iOS 26 or later); to run it on an iPhone,
choose your own signing team and, if needed, change the bundle identifier. Training on the phone needs at least
80 nights recorded with an Apple Watch.

- `Resources/model.json`: the built-in model, the same recipe and settings as `model.py`, fitted on all 1,178 nights
  of both participants up to 2026-11-23, including P01's nights after the study period (which the study does not
  use). It holds only model parameters (trees, coefficients, network weights) and the medians, means and spreads
  of the 79 inputs used to standardize them; no per-night records.
- `Resources/nights.json`: the "Demo week" data source. It is **synthetic**: a made-up user with morning
  schedules, whose inputs were computed with `features.py`.

A ready-built package is attached to the GitHub release (an unsigned `.ipa` for an iPhone, which you re-sign with
your own Apple ID, and a build for the iOS Simulator on a Mac).

The app's third data source, "developer archive", reads raw records copied into the app's Documents folder and
was only used to test the app in the iOS Simulator (whose Health store is empty); the archive itself is private.
