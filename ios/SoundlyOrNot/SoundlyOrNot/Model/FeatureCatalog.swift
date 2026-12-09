import Foundation

/// Readable name and display format of every model input, grouped the way people think about them.
/// `kind` is one of the formats understood by `Fmt.input`.
enum FeatureCatalog {
    struct Entry { let key, label, kind: String }
    struct Section: Identifiable {
        let title: String
        let entries: [Entry]
        var id: String { title }
    }

    private static func e(_ key: String, _ label: String, _ kind: String) -> Entry { Entry(key: key, label: label, kind: kind) }

    static let sections: [Section] = [
        Section(title: "Last night", entries: [
            e("prev_tst", "Time asleep last night", "duration"),
            e("prev_onset", "Fell asleep last night", "clockNoon"),
            e("prev_offset", "Woke up this morning", "clockNoon"),
            e("prev_awake", "Awakenings last night", "count"),
            e("sleep_debt", "Sleep debt vs. typical", "signedDuration"),
            e("hours_awake", "Time awake today", "hours"),
            e("nap_min", "Nap time today", "duration"),
            e("nap_n", "Naps today", "count"),
        ]),
        Section(title: "Sleep habits", entries: [
            e("tst_7_med", "Typical time asleep, 7 nights", "duration"),
            e("tst_7_std", "Variation in time asleep, 7 nights", "duration"),
            e("onset_7_med", "Typical bedtime, 7 nights", "clockNoon"),
            e("onset_7_std", "Variation in bedtime, 7 nights", "duration"),
            e("offset_7_med", "Typical wake-up, 7 nights", "clockNoon"),
            e("offset_7_std", "Variation in wake-up, 7 nights", "duration"),
            e("awake_7_mean", "Average awakenings, 7 nights", "decimal"),
            e("n_nights_7", "Nights recorded in the last 7", "count"),
            e("tst_28_med", "Typical time asleep, 28 nights", "duration"),
            e("onset_28_med", "Typical bedtime, 28 nights", "clockNoon"),
            e("offset_28_med", "Typical wake-up, 28 nights", "clockNoon"),
        ]),
        Section(title: "Recent trends", entries: [
            e("tst_ewma", "Time asleep, recent trend", "duration"),
            e("onset_ewma", "Bedtime, recent trend", "clockNoon"),
            e("offset_ewma", "Wake-up, recent trend", "clockNoon"),
            e("awake_ewma", "Awakenings, recent trend", "decimal"),
            e("tst_same_wd", "Time asleep, same weekday last week", "duration"),
            e("onset_same_wd", "Bedtime, same weekday last week", "clockNoon"),
            e("offset_same_wd", "Wake-up, same weekday last week", "clockNoon"),
            e("awake_same_wd", "Awakenings, same weekday last week", "count"),
        ]),
        Section(title: "Activity today", entries: [
            e("steps", "Steps", "count"),
            e("energy_kcal", "Active energy", "kcal"),
            e("exercise_min", "Exercise", "minutes"),
            e("daylight_min", "Time in daylight", "minutes"),
            e("workout_n", "Workouts", "count"),
            e("workout_min", "Workout time", "minutes"),
            e("min_since_workout", "Time since last workout", "duration"),
            e("evening_workout", "Workout after 18:00", "flag"),
        ]),
        Section(title: "Heart", entries: [
            e("hr_1h_med", "Heart rate, last hour", "bpm"),
            e("hr_1h_std", "Heart-rate spread, last hour", "bpmDecimal"),
            e("hr_3h_med", "Heart rate, last 3 hours", "bpm"),
            e("hr_3h_std", "Heart-rate spread, last 3 hours", "bpmDecimal"),
            e("hr_day_med", "Heart rate, daytime", "bpm"),
            e("hr_day_p05", "Low daytime heart rate (5th percentile)", "bpm"),
            e("rhr_prev", "Resting heart rate", "bpm"),
            e("rhr_trend_7", "Resting heart rate vs. 7-day typical", "signedBpm"),
            e("sdnn_day_mean", "Heart-rate variability today", "ms"),
            e("sdnn_day_n", "Variability readings today", "count"),
            e("sdnn_last", "Latest variability reading", "ms"),
            e("sdnn_last_age_h", "Time since latest variability reading", "hours"),
            e("sdnn_rel_28", "Variability vs. 28-day typical", "ratio"),
        ]),
        Section(title: "Overnight vitals", entries: [
            e("resp_prev", "Breathing rate last night", "breaths"),
            e("spo2_prev", "Blood oxygen last night", "percent"),
            e("wrist_temp_dev", "Wrist temperature vs. typical", "signedCelsius"),
        ]),
        Section(title: "Calendar", entries: [
            e("cal_n_today", "Events today", "count"),
            e("cal_last_end_h", "Last event today ends", "clockHour"),
            e("cal_n_tomorrow", "Events tomorrow", "count"),
            e("cal_first_tomorrow_h", "First event tomorrow", "clockHour"),
            e("cal_exam_48h", "Exam within 48 hours", "flag"),
            e("wake_gap_h", "First event vs. typical wake-up", "signedHours"),
            e("prev_wake_gap_h", "First event vs. this morning's wake-up", "signedHours"),
            e("window_h", "Typical bedtime to first event", "hours"),
        ]),
        Section(title: "Similar nights", entries: [
            e("an_n", "Past nights with a similar next morning", "count"),
            e("an_days", "Days since the latest similar night", "count"),
            e("an_tst", "Time asleep on similar nights", "duration"),
            e("an_onset", "Bedtime on similar nights", "clockNoon"),
            e("an_offset", "Wake-up on similar nights", "clockNoon"),
            e("an_offset_sd", "Variation in wake-up on similar nights", "duration"),
            e("an_awake", "Awakenings on similar nights", "decimal"),
            e("dt_tst", "Time asleep, same kind of day", "duration"),
            e("dt_onset", "Bedtime, same kind of day", "clockNoon"),
            e("dt_offset", "Wake-up, same kind of day", "clockNoon"),
            e("lead_hist", "Usual gap from wake-up to first event", "signedHours"),
            e("lead_last", "Latest gap from wake-up to first event", "signedHours"),
            e("cal_wake_pred", "Wake-up implied by tomorrow's first event", "clockNoon"),
        ]),
        Section(title: "Missing data", entries: [
            e("prev_night_missing", "Last night not recorded", "flag"),
            e("wake_imputed", "Wake-up time estimated", "flag"),
            e("hr_missing", "Too few heart-rate readings", "flag"),
            e("sdnn_missing", "No variability reading today", "flag"),
            e("daylight_missing", "No daylight data", "flag"),
            e("physio_missing", "No overnight vitals", "flag"),
            e("cal_missing", "No calendar data", "flag"),
        ]),
    ]

    static let byKey: [String: Entry] = Dictionary(uniqueKeysWithValues: sections.flatMap(\.entries).map { ($0.key, $0) })

    /// The model's inputs, in the order the model expects them.
    static let order: [String] = [
        "prev_tst", "prev_onset", "prev_offset", "prev_awake", "tst_7_med", "tst_7_std",
        "onset_7_med", "onset_7_std", "offset_7_med", "offset_7_std", "awake_7_mean", "n_nights_7",
        "tst_28_med", "onset_28_med", "offset_28_med", "sleep_debt", "hours_awake", "nap_min",
        "nap_n", "prev_night_missing", "wake_imputed", "steps", "energy_kcal", "exercise_min",
        "daylight_min", "workout_n", "workout_min", "min_since_workout", "evening_workout", "daylight_missing",
        "hr_1h_med", "hr_1h_std", "hr_3h_med", "hr_3h_std", "hr_day_p05", "hr_day_med",
        "sdnn_day_mean", "sdnn_day_n", "sdnn_last", "sdnn_last_age_h", "sdnn_rel_28", "rhr_prev",
        "rhr_trend_7", "hr_missing", "sdnn_missing", "resp_prev", "spo2_prev", "wrist_temp_dev",
        "physio_missing", "cal_n_today", "cal_last_end_h", "cal_n_tomorrow", "cal_first_tomorrow_h", "cal_exam_48h",
        "cal_missing", "wake_gap_h", "window_h", "prev_wake_gap_h", "tst_ewma", "tst_same_wd",
        "onset_ewma", "onset_same_wd", "offset_ewma", "offset_same_wd", "awake_ewma", "awake_same_wd",
        "an_tst", "an_onset", "an_offset", "an_awake", "an_n", "an_days",
        "an_offset_sd", "lead_hist", "lead_last", "dt_offset", "dt_onset", "dt_tst",
        "cal_wake_pred",
    ]

    /// The handful of inputs shown as cards on the main screens.
    static let highlights: [InputGroup] = [
        InputGroup(title: "Sleep", icon: "bed.double.fill", items: [
            InputItem(key: "prev_tst", label: "Asleep last night", kind: "duration"),
            InputItem(key: "prev_onset", label: "Fell asleep", kind: "clockNoon"),
            InputItem(key: "prev_offset", label: "Woke up", kind: "clockNoon"),
            InputItem(key: "prev_awake", label: "Awakenings last night", kind: "count"),
            InputItem(key: "tst_7_med", label: "Typical sleep, last 7 nights", kind: "duration"),
            InputItem(key: "sleep_debt", label: "Sleep debt vs. typical", kind: "signedDuration"),
            InputItem(key: "hours_awake", label: "Time awake today", kind: "hours"),
            InputItem(key: "nap_min", label: "Naps today", kind: "duration"),
        ]),
        InputGroup(title: "Activity", icon: "figure.walk", items: [
            InputItem(key: "steps", label: "Steps", kind: "count"),
            InputItem(key: "energy_kcal", label: "Active energy", kind: "kcal"),
            InputItem(key: "exercise_min", label: "Exercise", kind: "minutes"),
            InputItem(key: "daylight_min", label: "Time in daylight", kind: "minutes"),
            InputItem(key: "workout_min", label: "Workouts", kind: "minutes"),
        ]),
        InputGroup(title: "Heart", icon: "heart.fill", items: [
            InputItem(key: "hr_3h_med", label: "Heart rate, last 3 h", kind: "bpm"),
            InputItem(key: "hr_day_med", label: "Heart rate, daytime", kind: "bpm"),
            InputItem(key: "rhr_prev", label: "Resting heart rate", kind: "bpm"),
            InputItem(key: "rhr_trend_7", label: "Resting HR vs. 7-day typical", kind: "signedBpm"),
            InputItem(key: "sdnn_day_mean", label: "Heart-rate variability", kind: "ms"),
            InputItem(key: "sdnn_rel_28", label: "HRV vs. 28-day typical", kind: "ratio"),
            InputItem(key: "resp_prev", label: "Breathing rate last night", kind: "breaths"),
            InputItem(key: "wrist_temp_dev", label: "Wrist temperature vs. typical", kind: "signedCelsius"),
        ]),
        InputGroup(title: "Schedule", icon: "calendar", items: [
            InputItem(key: "cal_n_today", label: "Events today", kind: "count"),
            InputItem(key: "cal_last_end_h", label: "Last event today ends", kind: "clockHour"),
            InputItem(key: "cal_n_tomorrow", label: "Events tomorrow", kind: "count"),
            InputItem(key: "cal_first_tomorrow_h", label: "First event tomorrow", kind: "clockHour"),
            InputItem(key: "wake_gap_h", label: "First event vs. usual wake-up", kind: "signedHours"),
            InputItem(key: "cal_exam_48h", label: "Exam within 48 h", kind: "flag"),
        ]),
        InputGroup(title: "Patterns", icon: "waveform.path.ecg", items: [
            InputItem(key: "tst_ewma", label: "Recent sleep trend", kind: "duration"),
            InputItem(key: "offset_same_wd", label: "Wake-up, same weekday last week", kind: "clockNoon"),
            InputItem(key: "an_offset", label: "Wake-up on similar-schedule nights", kind: "clockNoon"),
            InputItem(key: "an_n", label: "Similar nights found", kind: "count"),
        ]),
    ]
}
