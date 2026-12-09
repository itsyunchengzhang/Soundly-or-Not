import Foundation

// Raw records -> the model's inputs for every day, using only what was known at 22:00 local time that day.
// The same rules as features.py (and the step de-duplication of data.py), written in Swift.

/// Samples of one type sorted by end time, for "everything that ended in [lo, hi)" queries.
struct SampleStream {
    private(set) var ends: [Double] = []
    private(set) var created: [Double] = []
    private(set) var values: [Double] = []

    init(_ samples: [Sample]) {
        let s = samples.sorted { $0.end < $1.end }
        ends = s.map(\.end)
        created = s.map(\.created)
        values = s.map(\.value)
    }

    /// Values (and end times) of samples with lo <= end < hi that had reached the phone by `available`.
    func window(_ lo: Double, _ hi: Double, available: Double) -> (values: [Double], ends: [Double]) {
        let a = Stat.lowerBound(ends, lo), b = Stat.lowerBound(ends, hi)
        var v: [Double] = [], e: [Double] = []
        if b > a {
            v.reserveCapacity(b - a)
            e.reserveCapacity(b - a)
            for i in a..<b where created[i] <= available {
                v.append(values[i])
                e.append(ends[i])
            }
        }
        return (v, e)
    }
}

enum StepDedup {
    /// Apple Watch and iPhone both count the same walk. Every sample is spread over the clock minutes it covers;
    /// within a device kind the largest device wins, and a minute uses the watch whenever the watch covered it.
    static func minutes(_ steps: [StepSample]) -> (start: [Double], steps: [Double]) {
        struct Key: Hashable { let minute: Int; let source: Int }
        var perDevice: [[Key: Double]] = [[:], [:]]              // 0 watch, 1 iPhone
        for s in steps {
            let a = Int(s.start.rounded(.down))
            let b = max(Int(s.end.rounded(.down)), a + 1)
            let kind = s.fromPhone ? 1 : 0
            var m = a / 60
            let last = (b - 1) / 60
            while m <= last {
                let lo = max(a, m * 60), hi = min(b, m * 60 + 60)
                perDevice[kind][Key(minute: m, source: s.source), default: 0] += s.value * Double(hi - lo) / Double(b - a)
                m += 1
            }
        }
        var perKind: [[Int: Double]] = [[:], [:]]
        for kind in 0..<2 {
            for (k, v) in perDevice[kind] {
                perKind[kind][k.minute] = max(perKind[kind][k.minute] ?? -.infinity, v)
            }
        }
        var chosen = perKind[0]
        for (m, v) in perKind[1] where chosen[m] == nil { chosen[m] = v }
        let order = chosen.keys.sorted()
        return (order.map { Double($0 * 60) }, order.map { chosen[$0]! })
    }
}

/// One day of the table: the inputs known at 22:00 and, once it has happened, that night's sleep.
struct DayRow {
    let day: Int
    let zone: String
    let cutoff: Double                     // 22:00 local, Unix seconds
    var values: [String: Double] = [:]     // NaN = missing
    var night: NightRecord?
    /// Median of the last 7 nights (14 if none), per target; NaN if there is no history.
    var baseline: [Double] = [.nan, .nan, .nan, .nan]

    var isTarget: Bool { night?.validTiming ?? false }

    /// Inputs in the model's order; nil marks a missing value.
    func inputs(_ features: [String]) -> [Double?] {
        features.map { name in
            guard let v = values[name], !v.isNaN else { return nil }
            return v
        }
    }
}

struct DayTable {
    var nights: [NightRecord] = []
    var days: [DayRow] = []                // consecutive days, oldest first

    func row(_ day: Int) -> DayRow? {
        guard let first = days.first?.day, day >= first, day - first < days.count else { return nil }
        return days[day - first]
    }

    /// Reports progress as (stage, fraction of that stage).
    typealias Progress = (String, Double) -> Void

    /// `through`: extend the table to this day (today) even though its night has not happened; `zone`: the
    /// device's time zone, used for days after the last recorded night and for records without one.
    /// `extraDays` (for an archive that ends in the past): days added after the last night, in that night's zone.
    static func build(_ archive: HealthArchive, through: Int? = nil, extraDays: Int = 0, zone deviceZone: String,
                      progress: Progress = { _, _ in }) -> DayTable {
        progress("Finding sleep sessions", 0)
        let (sessions, nights) = SleepBuilder.build(archive.sleep, fallbackZone: deviceZone)
        guard let firstDay = nights.first?.day, let lastNight = nights.last?.day else { return DayTable() }
        let lastDay = max(lastNight + extraDays, through ?? lastNight)
        let laterZone = through == nil ? nights[nights.count - 1].zone : deviceZone
        let count = lastDay - firstDay + 1

        var nightOf = [NightRecord?](repeating: nil, count: count)
        for n in nights { nightOf[n.day - firstDay] = n }
        // day d uses the time zone of night d; gaps keep the previous zone, days after the last night the device's
        var zones = [String](repeating: deviceZone, count: count)
        var current = nights[0].zone
        for i in 0..<count {
            if let n = nightOf[i] { current = n.zone } else if i + firstDay > lastNight { current = laterZone }
            zones[i] = current
        }

        progress("Removing double-counted steps", 0)
        let stepSeries = StepDedup.minutes(archive.steps)
        let heart = SampleStream(archive.heartRate)
        // one measurement protocol for the whole history: spot readings of about a minute (SDNN_MAX_WINDOW_S in features.py)
        let sdnn = SampleStream(archive.sdnn.filter { $0.end - $0.start <= 70 })
        let resting = SampleStream(archive.restingHR)
        let energy = SampleStream(archive.energy)
        let exercise = SampleStream(archive.exercise)
        let daylight = SampleStream(archive.daylight)
        let respiratory = SampleStream(archive.respiratory)
        let oxygen = SampleStream(archive.oxygen)
        let wrist = SampleStream(archive.wristTemp)
        let workouts = archive.workouts.sorted { $0.end < $1.end }
        let workoutEnds = workouts.map(\.end)
        let naps = sessions.filter { !$0.isMain }
        let events = archive.events.sorted { $0.start < $1.start }
        let eventStarts = events.map(\.start)
        let hour = 3600.0

        var rows: [DayRow] = []
        rows.reserveCapacity(count)
        var wristPrev = [Double](repeating: .nan, count: count)
        var firstEvent = [Double](repeating: .nan, count: count)      // first event tomorrow at or after 05:00, hours

        for i in 0..<count {
            if i % 64 == 0 { progress("Summarizing each day", Double(i) / Double(count)) }
            let d = firstDay + i
            let z = zones[i]
            let cutoff = Day.time(d, hour: 22, zone: z)
            let midnight = Day.time(d, hour: 0, zone: z)
            let prev = i > 0 ? nightOf[i - 1] : nil
            var f: [String: Double] = [:]

            let wake: Double
            if let p = prev, midnight - 6 * hour < p.offset, p.offset < cutoff - hour {
                wake = p.offset
                f["wake_imputed"] = 0
            } else {
                wake = Day.time(d, hour: 7, zone: z)
                f["wake_imputed"] = 1
            }
            f["hours_awake"] = (cutoff - wake) / hour

            // ---- heart rate and heart-rate variability
            let hrDay = heart.window(wake, cutoff, available: cutoff).values
            let hr1 = heart.window(cutoff - hour, cutoff, available: cutoff).values
            let hr3 = heart.window(cutoff - 3 * hour, cutoff, available: cutoff).values
            f["hr_1h_med"] = hr1.count >= 3 ? Stat.median(hr1) : .nan
            f["hr_1h_std"] = hr1.count >= 3 ? Stat.std(hr1) : .nan
            f["hr_3h_med"] = hr3.count >= 3 ? Stat.median(hr3) : .nan
            f["hr_3h_std"] = hr3.count >= 3 ? Stat.std(hr3) : .nan
            f["hr_day_p05"] = hrDay.count >= 10 ? Stat.percentile(hrDay, 5) : .nan
            f["hr_day_med"] = hrDay.count >= 10 ? Stat.median(hrDay) : .nan
            let hrMissing = hrDay.count < 10
            f["hr_missing"] = hrMissing ? 1 : 0
            let sd = sdnn.window(wake, cutoff, available: cutoff).values
            f["sdnn_day_mean"] = Stat.mean(sd)
            f["sdnn_day_n"] = Double(sd.count)
            let sd24 = sdnn.window(cutoff - 24 * hour, cutoff, available: cutoff)
            f["sdnn_last"] = sd24.values.last ?? .nan
            f["sdnn_last_age_h"] = sd24.ends.last.map { (cutoff - $0) / hour } ?? .nan
            f["sdnn_missing"] = sd.isEmpty ? 1 : 0
            f["rhr_prev"] = resting.window(cutoff - 72 * hour, cutoff, available: cutoff).values.last ?? .nan

            // ---- activity since waking
            let s0 = Stat.lowerBound(stepSeries.start, wake), s1 = Stat.lowerBound(stepSeries.start, cutoff - 60)
            if s1 > s0 {
                f["steps"] = stepSeries.steps[s0..<s1].reduce(0, +)
            } else {
                f["steps"] = hrMissing ? .nan : 0
            }
            let en = energy.window(wake, cutoff, available: cutoff).values
            f["energy_kcal"] = en.isEmpty ? .nan : en.reduce(0, +)
            let ex = exercise.window(wake, cutoff, available: cutoff).values
            f["exercise_min"] = ex.isEmpty ? (hrMissing ? .nan : 0) : ex.reduce(0, +)
            let dl = daylight.window(wake, cutoff, available: cutoff).values
            f["daylight_min"] = dl.isEmpty ? .nan : dl.reduce(0, +)
            f["daylight_missing"] = dl.isEmpty ? 1 : 0
            var workoutCount = 0.0, workoutMinutes = 0.0, lastEnd = 0.0
            for k in Stat.lowerBound(workoutEnds, wake)..<Stat.lowerBound(workoutEnds, cutoff)
            where workouts[k].start >= wake - hour {
                workoutCount += 1
                workoutMinutes += workouts[k].minutes
                lastEnd = max(lastEnd, workouts[k].end)
            }
            f["workout_n"] = workoutCount
            f["workout_min"] = workoutMinutes
            f["min_since_workout"] = workoutCount > 0 ? (cutoff - lastEnd) / 60 : .nan
            f["evening_workout"] = workoutCount > 0 && lastEnd >= Day.time(d, hour: 18, zone: z) ? 1 : 0

            // ---- naps today
            var napMinutes = 0.0, napCount = 0.0
            for n in naps where n.onset >= wake && n.offset <= cutoff {
                napMinutes += n.asleepMinutes
                napCount += 1
            }
            f["nap_min"] = napMinutes
            f["nap_n"] = napCount

            // ---- last night's breathing, blood oxygen and wrist temperature
            if let p = prev {
                let rr = respiratory.window(p.onset, p.offset, available: cutoff).values
                let sp = oxygen.window(p.onset, p.offset, available: cutoff).values
                let wt = wrist.window(p.onset, min(p.offset + 3 * hour, cutoff), available: cutoff).values
                f["resp_prev"] = Stat.median(rr)
                f["spo2_prev"] = Stat.median(sp)
                wristPrev[i] = Stat.mean(wt)
            } else {
                f["resp_prev"] = .nan
                f["spo2_prev"] = .nan
            }
            f["physio_missing"] = f["resp_prev"]!.isNaN ? 1 : 0

            // ---- calendar: only times and the exam flag are used, never titles
            if let start = archive.calendarStart, d >= start {
                let tomorrow = Day.time(d + 1, hour: 0, zone: z)
                let dayAfter = Day.time(d + 2, hour: 0, zone: z)
                let a0 = Stat.lowerBound(eventStarts, midnight), a1 = Stat.lowerBound(eventStarts, tomorrow)
                let a2 = Stat.lowerBound(eventStarts, dayAfter)
                f["cal_n_today"] = Double(a1 - a0)
                // multi-day events are capped at midnight so the value stays within the day
                f["cal_last_end_h"] = a1 > a0 ? (events[a0..<a1].map { min($0.end, tomorrow) }.max()! - midnight) / hour : .nan
                f["cal_n_tomorrow"] = Double(a2 - a1)
                // events between 00:00 and 05:00 are not morning commitments
                if let first = events[a1..<a2].first(where: { ($0.start - tomorrow) / hour >= 5 }) {
                    firstEvent[i] = (first.start - tomorrow) / hour
                }
                let b0 = Stat.lowerBound(eventStarts, cutoff), b1 = Stat.lowerBound(eventStarts, cutoff + 48 * hour)
                let exam = events[b0..<b1].contains(where: \.isExam)
                    || archive.examDays.contains(d + 1) || archive.examDays.contains(d + 2)
                f["cal_exam_48h"] = exam ? 1 : 0
                f["cal_missing"] = 0
            } else {
                for k in ["cal_n_today", "cal_last_end_h", "cal_n_tomorrow", "cal_exam_48h"] { f[k] = .nan }
                f["cal_missing"] = 1
            }
            f["cal_first_tomorrow_h"] = firstEvent[i]
            rows.append(DayRow(day: d, zone: z, cutoff: cutoff, values: f, night: nightOf[i]))
        }

        progress("Building sleep history", 0)
        History.fill(&rows, wristPrev: wristPrev, firstEvent: firstEvent)
        return DayTable(nights: nights, days: rows)
    }
}

/// Everything that depends on earlier days: habits, trends, and "nights like tomorrow".
private enum History {
    /// Non-missing values of the `window` days strictly before day `i`.
    private static func past(_ a: [Double], _ i: Int, _ window: Int) -> [Double] {
        guard i > 0 else { return [] }
        return a[max(0, i - window)..<i].filter { !$0.isNaN }
    }

    private static func lag(_ a: [Double], _ i: Int, _ k: Int) -> Double { i - k >= 0 ? a[i - k] : .nan }

    static func fill(_ rows: inout [DayRow], wristPrev: [Double], firstEvent: [Double]) {
        // [target][day]; NaN = no (trusted) value
        let label: [[Double]] = (0..<4).map { j in rows.map { $0.night?.labels[j] ?? .nan } }
        let n = rows.count
        let short = ["tst", "onset", "offset", "awake"]
        let sdnnMean = rows.map { $0.values["sdnn_day_mean"] ?? .nan }
        let rhr = rows.map { $0.values["rhr_prev"] ?? .nan }

        // ---- "nights like tomorrow" (similar_nights in features.py)
        let morning = firstEvent.map { $0.isNaN || $0 >= 12 ? Double.nan : $0 }      // a morning event, or none
        let weekend = rows.map { [4, 5].contains(Day.weekday($0.day)) }             // Friday and Saturday nights
        let lead = (0..<n).map { morning[$0] - (label[2][$0] / 60 - 12) }           // how long before the event they woke

        for i in 0..<n {
            var f = rows[i].values
            // ---- sleep habits (nights strictly before this one)
            f["prev_tst"] = lag(label[0], i, 1)
            f["prev_onset"] = lag(label[1], i, 1)
            f["prev_offset"] = lag(label[2], i, 1)
            f["prev_awake"] = lag(label[3], i, 1)
            for j in 0..<3 {
                let week = past(label[j], i, 7)
                f["\(short[j])_7_med"] = Stat.median(week)
                f["\(short[j])_7_std"] = Stat.std(week, ddof: 1)
                f["\(short[j])_28_med"] = Stat.median(past(label[j], i, 28))
            }
            f["awake_7_mean"] = Stat.mean(past(label[3], i, 7))
            f["n_nights_7"] = i == 0 ? .nan : Double(past(label[0], i, 7).count)
            f["sleep_debt"] = f["tst_7_med"]! - f["prev_tst"]!
            f["prev_night_missing"] = f["prev_tst"]!.isNaN ? 1 : 0

            // ---- body baselines (days strictly before this one)
            f["sdnn_rel_28"] = sdnnMean[i] / Stat.median(past(sdnnMean, i, 28))
            f["rhr_trend_7"] = rhr[i] - Stat.median(past(rhr, i, 7))
            f["wrist_temp_dev"] = wristPrev[i] - Stat.median(past(wristPrev, i, 30))

            // ---- how much room tomorrow's first event leaves
            let first = firstEvent[i]
            f["wake_gap_h"] = first - (f["offset_7_med"]! / 60 - 12)
            f["window_h"] = first - (f["onset_7_med"]! / 60 - 12)
            f["prev_wake_gap_h"] = first - (f["prev_offset"]! / 60 - 12)

            // ---- recency-weighted history (half-life 3 nights) and the same weekday last week
            var base = [Double](repeating: .nan, count: 4)
            for j in 0..<4 {
                var num = 0.0, den = 0.0
                for k in 1...14 {
                    let v = lag(label[j], i, k)
                    if !v.isNaN {
                        let w = pow(0.5, Double(k - 1) / 3)
                        num += w * v
                        den += w
                    }
                }
                f["\(short[j])_ewma"] = den > 0 ? num / den : .nan
                f["\(short[j])_same_wd"] = lag(label[j], i, 7)
                let week = past(label[j], i, 7)
                base[j] = Stat.median(week.isEmpty ? past(label[j], i, 14) : week)
            }
            rows[i].baseline = base

            // ---- the last nights whose next morning looked like tomorrow's
            let lo = max(0, i - 120)
            let ok = (lo..<i).filter { !label[2][$0].isNaN }
            f["an_n"] = 0
            for k in ["an_tst", "an_onset", "an_offset", "an_awake", "an_days", "an_offset_sd", "lead_hist", "lead_last",
                      "dt_offset", "dt_onset", "dt_tst"] { f[k] = .nan }
            if !ok.isEmpty {
                let similar: [Int]
                if !morning[i].isNaN {
                    similar = ok.filter { abs(morning[$0] - morning[i]) <= 0.34 }       // same slot, within 20 minutes
                } else {
                    similar = ok.filter { morning[$0].isNaN && weekend[$0] == weekend[i] }
                }
                let sim = Array(similar.suffix(5))
                if let last = sim.last {
                    for j in 0..<4 {
                        f["an_\(short[j])"] = Stat.median(sim.map { label[j][$0] }.filter { !$0.isNaN })
                    }
                    f["an_n"] = Double(sim.count)
                    f["an_days"] = Double(i - last)
                    f["an_offset_sd"] = sim.count > 1 ? Stat.std(sim.map { label[2][$0] }) : .nan
                }
                let sameType = Array(ok.filter { weekend[$0] == weekend[i] }.suffix(5))
                if !sameType.isEmpty {
                    f["dt_offset"] = Stat.median(sameType.map { label[2][$0] })
                    f["dt_onset"] = Stat.median(sameType.map { label[1][$0] })
                    f["dt_tst"] = Stat.median(sameType.map { label[0][$0] })
                }
                let leads = Array(ok.filter { !lead[$0].isNaN }.suffix(10))
                if let last = leads.last {
                    f["lead_hist"] = Stat.median(leads.map { lead[$0] })
                    f["lead_last"] = lead[last]
                }
            }
            f["cal_wake_pred"] = (morning[i] - f["lead_hist"]! + 12) * 60
            rows[i].values = f
        }
    }
}
