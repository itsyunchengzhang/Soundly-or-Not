import Foundation

// Raw records, independent of where they come from (HealthKit, EventKit, or a developer archive).
// All times are Unix seconds (UTC).

/// One Apple Watch quantity sample. `created` is when it reached the phone (the end time if unknown).
struct Sample {
    var start, end, created, value: Double
}

struct StepSample {
    var start, end, value: Double
    var fromPhone: Bool
    var source: Int                  // index of the device that wrote it
}

/// One Apple Watch sleep record. `stage` is the HKCategoryValueSleepAnalysis raw value:
/// 0 in bed, 1 asleep (unspecified), 2 awake, 3 core, 4 deep, 5 REM.
struct SleepSegment {
    var start, end: Double
    var stage: Int
    var zone: String?
}

struct WorkoutRecord {
    var start, end, minutes: Double
}

/// A timed calendar event. Only its times and whether it looks like an exam are kept; the title is not.
struct CalendarEvent {
    var start, end: Double
    var isExam: Bool
}

struct HealthArchive {
    var heartRate: [Sample] = []
    var sdnn: [Sample] = []
    var restingHR: [Sample] = []
    var energy: [Sample] = []
    var exercise: [Sample] = []
    var daylight: [Sample] = []
    var respiratory: [Sample] = []
    var oxygen: [Sample] = []
    var wristTemp: [Sample] = []
    var steps: [StepSample] = []
    var sleep: [SleepSegment] = []
    var workouts: [WorkoutRecord] = []
    var events: [CalendarEvent] = []
    /// Days (see `Day`) with an all-day exam.
    var examDays: Set<Int> = []
    /// First day the calendar can be trusted; nil = no calendar.
    var calendarStart: Int?

    var recordCount: Int {
        heartRate.count + sdnn.count + restingHR.count + energy.count + exercise.count + daylight.count
            + respiratory.count + oxygen.count + wristTemp.count + steps.count + sleep.count + workouts.count + events.count
    }
}

/// Civil days as integers (days since 1970-01-01), so that "the day before" is `day - 1` in any time zone.
enum Day {
    static func from(year: Int, month: Int, day: Int) -> Int {
        let y = month <= 2 ? year - 1 : year
        let era = (y >= 0 ? y : y - 399) / 400
        let yoe = y - era * 400
        let doy = (153 * (month + (month > 2 ? -3 : 9)) + 2) / 5 + day - 1
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy
        return era * 146097 + doe - 719468
    }

    static func civil(_ z0: Int) -> (year: Int, month: Int, day: Int) {
        let z = z0 + 719468
        let era = (z >= 0 ? z : z - 146096) / 146097
        let doe = z - era * 146097
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100)
        let mp = (5 * doy + 2) / 153
        let d = doy - (153 * mp + 2) / 5 + 1
        let m = mp < 10 ? mp + 3 : mp - 9
        return (yoe + era * 400 + (m <= 2 ? 1 : 0), m, d)
    }

    static func string(_ day: Int) -> String {
        let c = civil(day)
        return String(format: "%04d-%02d-%02d", c.year, c.month, c.day)
    }

    static func parse(_ s: String) -> Int? {
        let p = s.prefix(10).split(separator: "-").compactMap { Int($0) }
        return p.count == 3 ? from(year: p[0], month: p[1], day: p[2]) : nil
    }

    /// Monday = 0 ... Sunday = 6.
    static func weekday(_ day: Int) -> Int { ((day + 3) % 7 + 7) % 7 }

    private static var zones: [String: TimeZone] = [:]
    private static let lock = NSLock()

    static func zone(_ id: String) -> TimeZone {
        lock.lock()
        defer { lock.unlock() }
        if let z = zones[id] { return z }
        let z = TimeZone(identifier: id) ?? .current
        zones[id] = z
        return z
    }

    /// Unix time of `hour:minute` local time on `day` in the given zone.
    static func time(_ day: Int, hour: Int, minute: Int = 0, zone id: String) -> Double {
        let z = zone(id)
        let wall = Double(day) * 86400 + Double(hour) * 3600 + Double(minute) * 60
        var t = wall - Double(z.secondsFromGMT(for: Date(timeIntervalSince1970: wall)))
        t = wall - Double(z.secondsFromGMT(for: Date(timeIntervalSince1970: t)))
        return t
    }

    /// Local civil day of a Unix time.
    static func of(_ t: Double, zone id: String) -> Int {
        let z = zone(id)
        return Int(((t + Double(z.secondsFromGMT(for: Date(timeIntervalSince1970: t)))) / 86400).rounded(.down))
    }
}

/// Small numeric helpers that follow NumPy / pandas conventions (NaN = missing).
enum Stat {
    static func median(_ v: [Double]) -> Double {
        guard !v.isEmpty else { return .nan }
        let s = v.sorted()
        let n = s.count
        return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
    }

    static func mean(_ v: [Double]) -> Double { v.isEmpty ? .nan : v.reduce(0, +) / Double(v.count) }

    /// Standard deviation; `ddof` 0 = population (NumPy default), 1 = sample (pandas default).
    static func std(_ v: [Double], ddof: Int = 0) -> Double {
        guard v.count > ddof else { return .nan }
        let m = mean(v)
        return (v.reduce(0) { $0 + ($1 - m) * ($1 - m) } / Double(v.count - ddof)).squareRoot()
    }

    /// Linear-interpolation percentile, `q` in 0...100.
    static func percentile(_ v: [Double], _ q: Double) -> Double {
        guard !v.isEmpty else { return .nan }
        let s = v.sorted()
        let pos = Double(s.count - 1) * q / 100
        let lo = Int(pos.rounded(.down)), hi = min(lo + 1, s.count - 1)
        return s[lo] + (s[hi] - s[lo]) * (pos - Double(lo))
    }

    /// First index whose value is >= x (the array is sorted ascending).
    static func lowerBound(_ a: [Double], _ x: Double) -> Int {
        var lo = 0, hi = a.count
        while lo < hi {
            let mid = (lo + hi) / 2
            if a[mid] < x { lo = mid + 1 } else { hi = mid }
        }
        return lo
    }
}

extension HealthArchive {
    /// Reads a developer archive of raw records (used to test on a simulator, whose Health store is empty).
    static func load(directory: URL) throws -> HealthArchive {
        func table(_ name: String, _ columns: Int) -> [[Double]] {
            guard let data = try? Data(contentsOf: directory.appendingPathComponent(name)) else { return [] }
            let n = data.count / 8 / columns
            return data.withUnsafeBytes { raw -> [[Double]] in
                var rows = [[Double]]()
                rows.reserveCapacity(n)
                for r in 0..<n {
                    rows.append((0..<columns).map { raw.loadUnaligned(fromByteOffset: (r * columns + $0) * 8, as: Double.self) })
                }
                return rows
            }
        }
        func samples(_ name: String) -> [Sample] {
            table(name + ".bin", 4).map { Sample(start: $0[0], end: $0[1], created: $0[2], value: $0[3]) }
        }
        struct Meta: Decodable {
            let zones: [String]
            let calendar_start: String?
            let exam_days: [String]
        }
        let meta = try JSONDecoder().decode(Meta.self, from: Data(contentsOf: directory.appendingPathComponent("meta.json")))
        var a = HealthArchive()
        a.heartRate = samples("HeartRate")
        a.sdnn = samples("HeartRateVariabilitySDNN")
        a.restingHR = samples("RestingHeartRate")
        a.energy = samples("ActiveEnergyBurned")
        a.exercise = samples("AppleExerciseTime")
        a.daylight = samples("TimeInDaylight")
        a.respiratory = samples("RespiratoryRate")
        a.oxygen = samples("OxygenSaturation")
        a.wristTemp = samples("AppleSleepingWristTemperature")
        a.steps = table("steps.bin", 5).map { StepSample(start: $0[0], end: $0[1], value: $0[2], fromPhone: $0[3] > 0.5, source: Int($0[4])) }
        a.sleep = table("sleep.bin", 4).map {
            SleepSegment(start: $0[0], end: $0[1], stage: Int($0[2]), zone: $0[3] >= 0 ? meta.zones[Int($0[3])] : nil)
        }
        a.workouts = table("workouts.bin", 3).map { WorkoutRecord(start: $0[0], end: $0[1], minutes: $0[2]) }
        a.events = table("events.bin", 3).map { CalendarEvent(start: $0[0], end: $0[1], isExam: $0[2] > 0.5) }
        a.examDays = Set(meta.exam_days.compactMap(Day.parse))
        a.calendarStart = meta.calendar_start.flatMap(Day.parse)
        return a
    }
}
