import Foundation

enum Fmt {
    /// "7 h 14 min", "34 min"
    static func duration(_ minutes: Double) -> String {
        guard minutes.isFinite else { return "–" }
        let m = Int(abs(minutes).rounded())
        if m < 60 { return "\(m) min" }
        return m % 60 == 0 ? "\(m / 60) h" : "\(m / 60) h \(m % 60) min"
    }

    /// "7 h 14", "34 min"
    static func shortDuration(_ minutes: Double) -> String {
        guard minutes.isFinite else { return "–" }
        let m = max(Int(minutes.rounded()), 0)
        return m < 60 ? "\(m) min" : "\(m / 60) h \(String(format: "%02d", m % 60))"
    }

    /// Minutes after local noon -> "01:10"
    static func clockAfterNoon(_ minutes: Double) -> String {
        guard minutes.isFinite else { return "–" }
        let m = ((Int(minutes.rounded()) + 720) % 1440 + 1440) % 1440
        return String(format: "%02d:%02d", m / 60, m % 60)
    }

    /// Hour of day -> "07:30"
    static func clockHour(_ hours: Double) -> String {
        guard hours.isFinite else { return "–" }
        let m = ((Int((hours * 60).rounded())) % 1440 + 1440) % 1440
        return String(format: "%02d:%02d", m / 60, m % 60)
    }

    static func signed(_ v: Double, _ body: String) -> String {
        (v > 0 ? "+" : v < 0 ? "−" : "") + body
    }

    private static let grouped: NumberFormatter = {
        let f = NumberFormatter()
        f.numberStyle = .decimal
        f.maximumFractionDigits = 0
        f.locale = Locale(identifier: "en_US")
        return f
    }()

    static func count(_ v: Double) -> String { grouped.string(from: NSNumber(value: v.rounded())) ?? "\(Int(v.rounded()))" }

    /// A model input, formatted by the `kind` given in nights.json.
    static func input(_ value: Double?, kind: String) -> String {
        guard let v = value else {
            switch kind {
            case "clockHour": return "None"
            default: return "No data"
            }
        }
        switch kind {
        case "duration": return duration(v)
        case "signedDuration": return signed(v, duration(v))
        case "clockNoon": return clockAfterNoon(v)
        case "clockHour": return clockHour(v)
        case "count": return count(v)
        case "kcal": return "\(count(v)) kcal"
        case "minutes": return "\(count(v)) min"
        case "bpm": return "\(count(v)) bpm"
        case "bpmDecimal": return String(format: "%.1f bpm", v)
        case "decimal": return String(format: "%.1f", v)
        case "percent": return String(format: "%.0f%%", v <= 1.5 ? v * 100 : v)
        case "signedBpm": return signed(v, "\(count(abs(v))) bpm")
        case "ms": return "\(count(v)) ms"
        case "breaths": return String(format: "%.1f /min", v)
        case "hours": return String(format: "%.1f h", v)
        case "signedHours": return signed(v, String(format: "%.1f h", abs(v)))
        case "signedCelsius": return signed(v, String(format: "%.2f °C", abs(v)))
        case "ratio":
            let p = (v - 1) * 100
            return signed(p, String(format: "%.0f%%", abs(p)))
        case "flag": return v >= 0.5 ? "Yes" : "No"
        default: return String(format: "%.2f", v)
        }
    }

    private static func formatter(_ format: String) -> DateFormatter {
        let f = DateFormatter()
        f.calendar = Calendar(identifier: .gregorian)
        f.locale = Locale(identifier: "en_US")
        f.dateFormat = format
        return f
    }

    private static let weekdayFormatter = formatter("EEE")
    private static let dayNumberFormatter = formatter("d")
    private static let longDayFormatter = formatter("EEEE, MMMM d")
    private static let mediumDayFormatter = formatter("EEE, MMM d")
    private static let isoFormatter = formatter("MMM d, yyyy")

    static func weekday(_ d: Date) -> String { weekdayFormatter.string(from: d) }
    static func dayNumber(_ d: Date) -> String { dayNumberFormatter.string(from: d) }
    static func longDay(_ d: Date) -> String { longDayFormatter.string(from: d) }
    static func mediumDay(_ d: Date) -> String { mediumDayFormatter.string(from: d) }
    static func fullDate(_ d: Date) -> String { isoFormatter.string(from: d) }

    static func milliseconds(_ ms: Double) -> String {
        ms < 1 ? String(format: "%.2f ms", ms) : String(format: "%.1f ms", ms)
    }
}
