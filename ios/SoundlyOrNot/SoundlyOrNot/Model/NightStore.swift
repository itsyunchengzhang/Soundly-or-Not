import Foundation
import Observation

/// One day's inputs (known at 22:00) and, for past nights, the sleep that was recorded afterwards.
struct Night: Codable, Identifiable, Hashable {
    struct Reference: Codable, Hashable { let mid, lo, hi: [Double] }
    let date: String
    let x: [Double?]
    let actual: [Double?]?
    let baseline: [Double?]
    /// Only in the bundled demo nights: the forecast of the same model file computed in Python (parity check).
    var ref: Reference?
    /// Sleep stages of the recorded night, for the chart: [start, end, stage], times in minutes after local noon,
    /// stage as in HealthKit (1 asleep without stage, 2 awake, 3 core, 4 deep, 5 REM). Only kept for the nights shown in Review.
    var stages: [[Double]]? = nil
    var id: String { date }

    var day: Date { Night.parser.date(from: date) ?? .now }
    static let parser: DateFormatter = {
        let f = DateFormatter()
        f.calendar = Calendar(identifier: .gregorian)
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd"
        return f
    }()
}

struct InputItem: Hashable { let key, label, kind: String }
struct InputGroup: Hashable, Identifiable {
    let title, icon: String
    let items: [InputItem]
    var id: String { title }
}

/// The bundled demo week (nights.json).
struct NightsFile: Decodable {
    let today: String
    let features: [String]
    let nights: [Night]
}

/// Which clock decides whether tonight's forecast is available.
enum DemoClock: String, CaseIterable, Identifiable {
    case real = "Real time"
    case evening = "Pretend it is 21:30"
    case night = "Pretend it is 22:05"
    var id: String { rawValue }
}

/// Where the nights come from.
enum DataSource: String, Codable {
    case demo, archive, health

    var badge: String {
        switch self {
        case .demo: "DEMO DATA"
        case .archive: "DEVELOPER ARCHIVE"
        case .health: "APPLE HEALTH"
        }
    }

    var name: String {
        switch self {
        case .demo: "Demo week"
        case .archive: "Developer archive"
        case .health: "Apple Health and Calendar"
        }
    }
}

/// Everything the screens need, computed from the raw records and kept on the device between launches.
struct Snapshot: Codable {
    struct Count: Codable, Hashable { let name: String; let count: Int }
    var source: DataSource
    var built: Date
    var today: Night?
    var history: [Night]            // the last seven recorded nights, most recent first
    var training: [Night]           // every night that can be a forecast target, oldest first
    var counts: [Count]             // records read, per kind
    var nights: Int                 // main-sleep nights found
    var hasCalendar: Bool
    var seconds: Double             // time to read and compute
}

/// How a model trained on this device did on nights it had not seen.
struct TrainReport: Codable, Equatable {
    var mode: String
    var nights: Int                 // nights the final model was fitted on
    var heldOut: Int                // the most recent nights, kept aside to measure the error
    var heldFrom, heldTo: String
    var newError, baselineError: [Double]
    var builtInError: [Double]?
    var coverage: [Double]          // % of held-out nights inside the 80% interval
    var seconds: Double
    var finished: Date
}

enum TrainState: Equatable {
    case idle, running, finished, stopped
    case failed(String)
}

enum LoadPhase: Equatable {
    case onboarding                 // first run: nothing chosen yet
    case loading
    case ready
    case failed(String)
}

@MainActor
@Observable
final class NightStore {
    static let forecastHour = 22

    // ---- models
    private(set) var builtIn: ModelFile?
    private(set) var personal: ModelFile?
    private(set) var engine: ForecastEngine?
    private(set) var report: TrainReport?
    var usePersonal: Bool {
        didSet {
            UserDefaults.standard.set(usePersonal, forKey: "usePersonal")
            activate()
        }
    }

    // ---- data
    private(set) var source: DataSource?
    private(set) var phase: LoadPhase = .onboarding
    private(set) var loadLabel = ""
    private(set) var loadFraction = 0.0
    private(set) var snapshot: Snapshot?
    private(set) var isRefreshing = false
    private(set) var isAsking = false           // the system permission sheets are up
    private(set) var askProblem: String?
    private(set) var demoFile: NightsFile?
    private(set) var forecasts: [String: Forecast] = [:]
    var clock: DemoClock = .real

    // ---- training
    private(set) var trainState: TrainState = .idle
    private(set) var trainFraction = 0.0
    private(set) var trainLabel = ""
    private var control: TrainControl?

    private var index: [String: Int] = [:]

    init() {
        usePersonal = UserDefaults.standard.bool(forKey: "usePersonal")
        if let url = Bundle.main.url(forResource: "model", withExtension: "json") {
            builtIn = try? JSONDecoder().decode(ModelFile.self, from: Data(contentsOf: url))
        }
        personal = Self.read(ModelFile.self, "personal-model.json")
        report = Self.read(TrainReport.self, "personal-report.json")
        if personal == nil { usePersonal = false }
        activate()
        index = Dictionary(uniqueKeysWithValues: featureNames.enumerated().map { ($1, $0) })
        if let raw = UserDefaults.standard.string(forKey: "source"), let saved = DataSource(rawValue: raw) {
            source = saved
            if let cached = Self.read(Snapshot.self, "snapshot.json"), cached.source == saved {
                snapshot = cached
                phase = .ready
            } else {
                phase = .loading
            }
            Task { await refresh() }
        }
    }

    // MARK: files

    private static var folder: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("SoundlyOrNot", isDirectory: true)
        try? FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        return base
    }

    private static func read<T: Decodable>(_ type: T.Type, _ name: String) -> T? {
        guard let data = try? Data(contentsOf: folder.appendingPathComponent(name)) else { return nil }
        return try? JSONDecoder().decode(type, from: data)
    }

    private static func write<T: Encodable>(_ value: T, _ name: String) {
        guard let data = try? JSONEncoder().encode(value) else { return }
        try? data.write(to: folder.appendingPathComponent(name), options: [.atomic, .completeFileProtection])
    }

    /// A developer archive of raw records copied into the app's Documents folder (testing on a simulator).
    static var archiveFolder: URL? {
        let documents = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        for candidate in [documents.appendingPathComponent("archive"), documents] {
            if FileManager.default.fileExists(atPath: candidate.appendingPathComponent("sleep.bin").path) { return candidate }
        }
        return nil
    }

    var hasDemoWeek: Bool { Bundle.main.url(forResource: "nights", withExtension: "json") != nil }

    // MARK: what the screens read

    var featureNames: [String] { engine?.model.features ?? builtIn?.features ?? FeatureCatalog.order }
    var groups: [InputGroup] { FeatureCatalog.highlights }
    var today: Night? { snapshot?.today }
    var history: [Night] { snapshot?.history ?? [] }
    var trainingNights: Int { snapshot?.training.count ?? 0 }
    var activeIsPersonal: Bool { usePersonal && personal != nil }

    var message: String? {
        if case .failed(let text) = phase { return text }
        return nil
    }

    func value(_ key: String, in night: Night) -> Double? {
        guard let i = index[key], i < night.x.count else { return nil }
        return night.x[i]
    }

    func forecast(for night: Night) -> Forecast? { forecasts[night.id] }

    /// True when the model in use was fitted on this night, so its forecast for it is not a real forecast.
    /// A model trained on this device has seen every night up to its last one. The built-in model has seen the
    /// study participants' nights up to `fitted_through`, which the developer archive holds; the synthetic demo week
    /// lies after that date.
    func modelHasSeen(_ night: Night) -> Bool {
        guard let model = engine?.model, night.date <= model.fitted_through else { return false }
        return activeIsPersonal || source != .health
    }

    /// Runs the active model on the device and remembers the result.
    @discardableResult
    func runForecast(for night: Night) -> Forecast? {
        guard let engine else { return nil }
        let f = engine.predict(night.x)
        forecasts[night.id] = f
        return f
    }

    /// Largest difference between the on-device forecast and the Python pipeline over the demo week
    /// (only meaningful for the built-in model on the demo nights).
    func parityGap() -> Double? {
        guard source == .demo, !activeIsPersonal, let engine, let file = demoFile else { return nil }
        var gap = 0.0
        for n in file.nights {
            guard let ref = n.ref else { continue }
            let f = engine.predict(n.x)
            for j in 0..<4 { gap = max(gap, abs(f.mid[j] - ref.mid[j]), abs(f.lo[j] - ref.lo[j]), abs(f.hi[j] - ref.hi[j])) }
        }
        return gap
    }

    private func activate() {
        let model = usePersonal ? (personal ?? builtIn) : (builtIn ?? personal)
        engine = model.map(ForecastEngine.init(model:))
        forecasts = [:]
    }

    // MARK: loading

    /// First run, or "change source" later.
    func choose(_ newSource: DataSource) async {
        guard !isAsking else { return }
        askProblem = nil
        if newSource == .health {
            // Ask while the first-run screen is still up. Switching screens first can leave the system
            // sheet without anything to present from, and the request then never returns.
            isAsking = true
            defer { isAsking = false }
            do {
                try await HealthKitSource().requestAccess()
            } catch {
                askProblem = "Health did not open its permission sheet: \((error as? LocalizedError)?.errorDescription ?? error.localizedDescription)"
                return
            }
            _ = await CalendarSource().requestAccess()
        }
        source = newSource
        UserDefaults.standard.set(newSource.rawValue, forKey: "source")
        snapshot = nil
        forecasts = [:]
        phase = .loading
        await refresh()
    }

    /// Back to the first-run screen (nothing is deleted).
    func chooseAgain() { phase = .onboarding }
    func cancelChoosing() { if snapshot != nil { phase = .ready } }

    /// Apple Health is read again when the app comes back to the screen or the clock passes 22:00, if the last read
    /// was before today's 22:00 or on another day, so that tonight's forecast uses the day as it stood at 22:00.
    func refreshIfStale(at now: Date = .now) async {
        guard source == .health, clock == .real, let built = snapshot?.built, !isRefreshing else { return }
        let calendar = Calendar.current
        let shift: TimeInterval = -4 * 3600                 // before 04:00 the evening still belongs to the previous day
        let day = now.addingTimeInterval(shift)
        guard let evening = calendar.date(bySettingHour: Self.forecastHour, minute: 0, second: 0, of: day) else { return }
        let otherDay = !calendar.isDate(built.addingTimeInterval(shift), inSameDayAs: day)
        if otherDay || (now >= evening && built < evening) { await refresh() }
    }

    /// Reads the source again and recomputes every input.
    func refresh() async {
        guard let source, !isRefreshing else { return }
        isRefreshing = true
        defer { isRefreshing = false }
        let features = featureNames
        let started = Date.now
        let report: @Sendable (String, Double) -> Void = { [weak self] label, fraction in
            Task { @MainActor [weak self] in
                self?.loadLabel = label
                self?.loadFraction = fraction
            }
        }
        do {
            var built: Snapshot
            switch source {
            case .demo:
                built = try loadDemo()
            case .archive:
                guard let folder = Self.archiveFolder else {
                    throw Problem("No developer archive in the app's Documents folder.")
                }
                built = try await Task.detached(priority: .userInitiated) {
                    report("Reading the archive", 0.05)
                    let archive = try HealthArchive.load(directory: folder)
                    let counts = Self.counts(archive)
                    // the archive ends in the past: the day after its last night plays the role of today
                    let table = DayTable.build(archive, extraDays: 1, zone: TimeZone.current.identifier) { report($0, 0.2 + 0.7 * $1) }
                    return Self.snapshot(table, today: (table.days.last?.day ?? 0), features: features, source: .archive,
                                         counts: counts, hasCalendar: archive.calendarStart != nil, sleep: archive.sleep)
                }.value
            case .health:
                let health = HealthKitSource()
                report("Asking for access to Health", 0)
                try await health.requestAccess()
                let calendar = CalendarSource()
                let calendarAllowed = await calendar.requestAccess()
                let loaded = try await health.load { report($0, 0.8 * $1) }
                var archive = loaded.archive
                let counts = loaded.counts
                let zone = TimeZone.current.identifier
                if calendarAllowed, let first = archive.sleep.map(\.start).min() {
                    report("Reading the calendar", 0.82)
                    calendar.load(into: &archive, from: Date(timeIntervalSince1970: first - 86400),
                                  to: Date.now.addingTimeInterval(3 * 86400), zone: zone)
                }
                let filled = archive
                let snapshotCounts = counts.map { Snapshot.Count(name: $0.0, count: $0.1) }
                    + [Snapshot.Count(name: "Calendar events", count: filled.events.count)]
                built = await Task.detached(priority: .userInitiated) {
                    // before 04:00 the evening still belongs to the previous day
                    let today = Day.of(Date.now.timeIntervalSince1970 - 4 * 3600, zone: zone)
                    let table = DayTable.build(filled, through: today, zone: zone) { report($0, 0.85 + 0.15 * $1) }
                    return Self.snapshot(table, today: today, features: features, source: .health, counts: snapshotCounts,
                                         hasCalendar: filled.calendarStart != nil, sleep: filled.sleep)
                }.value
            }
            guard self.source == source else { return }
            built.seconds = Date.now.timeIntervalSince(started)
            snapshot = built
            forecasts = [:]
            phase = .ready
            if source != .demo { Self.write(built, "snapshot.json") }
        } catch {
            guard self.source == source else { return }
            let text = (error as? LocalizedError)?.errorDescription ?? error.localizedDescription
            // keep showing the last good data if there is some
            phase = snapshot == nil ? .failed(text) : .ready
        }
    }

    private struct Problem: LocalizedError {
        let errorDescription: String?
        init(_ text: String) { errorDescription = text }
    }

    private func loadDemo() throws -> Snapshot {
        guard let url = Bundle.main.url(forResource: "nights", withExtension: "json") else {
            throw Problem("This build has no demo week.")
        }
        let file = try JSONDecoder().decode(NightsFile.self, from: Data(contentsOf: url))
        demoFile = file
        return Snapshot(source: .demo, built: .now, today: file.nights.last, history: Array(file.nights.dropLast().reversed()),
                        training: [], counts: [], nights: max(file.nights.count - 1, 0), hasCalendar: true, seconds: 0)
    }

    nonisolated private static func counts(_ a: HealthArchive) -> [Snapshot.Count] {
        let pairs: [(String, Int)] = [
            ("Sleep stages", a.sleep.count), ("Heart rate", a.heartRate.count), ("Heart-rate variability", a.sdnn.count),
            ("Resting heart rate", a.restingHR.count), ("Active energy", a.energy.count), ("Exercise minutes", a.exercise.count),
            ("Time in daylight", a.daylight.count), ("Respiratory rate", a.respiratory.count), ("Blood oxygen", a.oxygen.count),
            ("Wrist temperature", a.wristTemp.count), ("Steps", a.steps.count), ("Workouts", a.workouts.count),
            ("Calendar events", a.events.count),
        ]
        return pairs.map { Snapshot.Count(name: $0.0, count: $0.1) }
    }

    nonisolated private static func snapshot(_ table: DayTable, today: Int, features: [String], source: DataSource,
                                             counts: [Snapshot.Count], hasCalendar: Bool, sleep: [SleepSegment]) -> Snapshot {
        func optional(_ v: [Double]) -> [Double?] { v.map { $0.isNaN ? nil : $0 } }
        func night(_ row: DayRow) -> Night {
            Night(date: Day.string(row.day), x: row.inputs(features), actual: row.night.map { optional($0.labels) },
                  baseline: optional(row.baseline))
        }
        let past = table.days.filter { $0.isTarget && $0.day < today }
        let todayRow = table.row(today).map { row -> Night in
            // tonight has not happened yet, whatever the records say
            Night(date: Day.string(row.day), x: row.inputs(features), actual: nil, baseline: optional(row.baseline))
        }
        let cleaned = SleepBuilder.clean(sleep)
        // the nights shown in Review also carry their stages, for the chart
        let history = past.suffix(7).reversed().map { row -> Night in
            var n = night(row)
            if let record = row.night {
                let noon = record.onset - record.onsetMinutes * 60
                n.stages = cleaned.filter { $0.end > record.onset && $0.start < record.offset }.map {
                    [(max($0.start, record.onset) - noon) / 60, (min($0.end, record.offset) - noon) / 60, Double($0.stage)]
                }
            }
            return n
        }
        return Snapshot(source: source, built: .now, today: todayRow, history: Array(history),
                        training: past.map(night), counts: counts, nights: table.nights.count, hasCalendar: hasCalendar, seconds: 0)
    }

    // MARK: training on the device

    var canTrain: Bool { trainingNights >= ChainTrainer.minimumNights && trainState != .running }

    /// Trains a new model from the nights on this device: first on the older 85% to measure the error on the
    /// most recent 15%, then on all of them. The current model stays in use until the run has finished.
    func startTraining(_ mode: ChainTrainer.Mode) {
        guard canTrain, let rows = snapshot?.training else { return }
        let control = TrainControl()
        self.control = control
        trainState = .running
        trainFraction = 0
        trainLabel = "Preparing"
        let features = featureNames
        let builtIn = builtIn
        let poll = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                let (fraction, label) = control.snapshot
                self?.trainFraction = fraction
                self?.trainLabel = label
                try? await Task.sleep(for: .milliseconds(60))
            }
        }
        Task.detached(priority: .userInitiated) { [weak self] in
            let outcome: Result<(ModelFile, TrainReport), Error>
            do {
                outcome = .success(try Self.train(rows, features: features, mode: mode, builtIn: builtIn, control: control))
            } catch {
                outcome = .failure(error)
            }
            await MainActor.run { [weak self] in
                poll.cancel()
                guard let self else { return }
                self.control = nil
                switch outcome {
                case .success(let (model, report)):
                    Self.write(model, "personal-model.json")
                    Self.write(report, "personal-report.json")
                    self.personal = model
                    self.report = report
                    self.trainFraction = 1
                    self.trainState = .finished
                    self.usePersonal = true
                case .failure(let error):
                    self.trainState = error is CancellationError ? .stopped : .failed(error.localizedDescription)
                }
            }
        }
    }

    /// Stops the run at the next tree or epoch; nothing is saved.
    func stopTraining() {
        trainLabel = "Stopping"
        control?.cancel()
    }

    func deletePersonalModel() {
        try? FileManager.default.removeItem(at: Self.folder.appendingPathComponent("personal-model.json"))
        try? FileManager.default.removeItem(at: Self.folder.appendingPathComponent("personal-report.json"))
        personal = nil
        report = nil
        trainState = .idle
        usePersonal = false
    }

    nonisolated private static func train(_ rows: [Night], features: [String], mode: ChainTrainer.Mode, builtIn: ModelFile?,
                                          control: TrainControl) throws -> (ModelFile, TrainReport) {
        let started = Date.now
        let X = rows.map { $0.x.map { $0 ?? .nan } }
        let Y = rows.map { r in (0..<4).map { r.actual?[$0] ?? .nan } }
        let n = rows.count
        let cut = Int(Double(n) * 0.85)
        let held = Array(cut..<n)

        // 1. fit on the older nights, measure on the most recent ones
        let trial = try ChainTrainer.fit(X: Array(X[0..<cut]), Y: Array(Y[0..<cut]), features: features, through: rows[cut - 1].date,
                                         mode: mode, builtIn: builtIn, control: control, from: 0, span: 0.5)
        let engine = ForecastEngine(model: trial)
        let forecasts = held.map { engine.predict(rows[$0].x) }
        let newError = ChainTrainer.error(held, Y: Y) { forecasts[$0 - cut].mid }
        let baselineError = ChainTrainer.error(held, Y: Y) { r in rows[r].baseline.map { $0 ?? .nan } }
        var builtInError: [Double]?
        if let builtIn {
            let reference = ForecastEngine(model: builtIn)
            builtInError = ChainTrainer.error(held, Y: Y) { reference.predict(rows[$0].x).mid }
        }
        var inside = [0.0, 0.0, 0.0, 0.0], count = [0.0, 0.0, 0.0, 0.0]
        for r in held {
            let f = forecasts[r - cut]
            for j in 0..<4 where !Y[r][j].isNaN {
                count[j] += 1
                if Y[r][j] >= f.lo[j] && Y[r][j] <= f.hi[j] { inside[j] += 1 }
            }
        }

        // 2. the model that is kept: fitted on every night
        let final = try ChainTrainer.fit(X: X, Y: Y, features: features, through: rows[n - 1].date, mode: mode, builtIn: builtIn,
                                         control: control, from: 0.5, span: 0.5)
        let report = TrainReport(mode: mode.rawValue, nights: n, heldOut: held.count, heldFrom: rows[cut].date, heldTo: rows[n - 1].date,
                                 newError: newError, baselineError: baselineError, builtInError: builtInError,
                                 coverage: (0..<4).map { count[$0] > 0 ? 100 * inside[$0] / count[$0] : .nan },
                                 seconds: Date.now.timeIntervalSince(started), finished: .now)
        return (final, report)
    }

    // MARK: clock

    /// Minutes after midnight, according to the chosen clock.
    func minuteOfDay(at now: Date) -> Int {
        switch clock {
        case .real:
            let c = Calendar.current.dateComponents([.hour, .minute], from: now)
            return (c.hour ?? 0) * 60 + (c.minute ?? 0)
        case .evening: return 21 * 60 + 30
        case .night: return 22 * 60 + 5
        }
    }

    func forecastIsOpen(at now: Date) -> Bool {
        let minute = minuteOfDay(at: now)
        // after midnight the evening's forecast stays open until 04:00
        return minute >= Self.forecastHour * 60 || (clock == .real && source == .health && minute < 4 * 60)
    }

    func minutesUntilForecast(at now: Date) -> Int { max(Self.forecastHour * 60 - minuteOfDay(at: now), 0) }
}
