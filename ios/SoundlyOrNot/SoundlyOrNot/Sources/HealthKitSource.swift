import Foundation
import HealthKit

/// Reads the records the forecast needs from Apple Health. Read-only: the app never writes to Health.
struct HealthKitSource {
    enum Failure: LocalizedError {
        case unavailable, noSleep(found: Int)

        var errorDescription: String? {
            switch self {
            case .unavailable:
                "Apple Health is not available on this device."
            case .noSleep(let found):
                found == 0
                    ? "No sleep records could be read. Allow access in Settings › Health › Data Access & Devices › Soundly or Not."
                    : "Health holds \(found) sleep records, but none with sleep stages from an Apple Watch."
            }
        }
    }

    let store = HKHealthStore()

    static var isAvailable: Bool { HKHealthStore.isHealthDataAvailable() }

    private static let perMinute = HKUnit.count().unitDivided(by: .minute())
    private static let quantities: [(id: HKQuantityTypeIdentifier, unit: HKUnit, name: String, path: WritableKeyPath<HealthArchive, [Sample]>)] = [
        (.heartRate, perMinute, "Heart rate", \.heartRate),
        (.heartRateVariabilitySDNN, .secondUnit(with: .milli), "Heart-rate variability", \.sdnn),
        (.restingHeartRate, perMinute, "Resting heart rate", \.restingHR),
        (.activeEnergyBurned, .kilocalorie(), "Active energy", \.energy),
        (.appleExerciseTime, .minute(), "Exercise minutes", \.exercise),
        (.timeInDaylight, .minute(), "Time in daylight", \.daylight),
        (.respiratoryRate, perMinute, "Respiratory rate", \.respiratory),
        (.oxygenSaturation, .percent(), "Blood oxygen", \.oxygen),
        (.appleSleepingWristTemperature, .degreeCelsius(), "Wrist temperature", \.wristTemp),
    ]

    static var readTypes: Set<HKObjectType> {
        var types: Set<HKObjectType> = [HKCategoryType(.sleepAnalysis), HKQuantityType(.stepCount), HKObjectType.workoutType()]
        for q in quantities { types.insert(HKQuantityType(q.id)) }
        return types
    }

    /// Shows the Health permission sheet the first time; later calls return at once.
    func requestAccess() async throws {
        guard Self.isAvailable else { throw Failure.unavailable }
        try await store.requestAuthorization(toShare: [], read: Self.readTypes)
    }

    /// 0 = Apple Watch, 1 = iPhone, nil = written by another app (not used, as in the study).
    private static func device(_ s: HKSample) -> Int? {
        let revision = s.sourceRevision
        guard revision.source.bundleIdentifier.hasPrefix("com.apple.health") else { return nil }
        let product = revision.productType ?? ""
        if product.hasPrefix("Watch") || s.device?.model == "Watch" { return 0 }
        if product.hasPrefix("iPhone") || s.device?.model == "iPhone" { return 1 }
        return nil
    }

    private func fetch(_ type: HKSampleType, from: Date?, to: Date?) async throws -> [HKSample] {
        try await withCheckedThrowingContinuation { continuation in
            let predicate = from == nil && to == nil ? nil
                : HKQuery.predicateForSamples(withStart: from, end: to, options: .strictEndDate)
            let query = HKSampleQuery(sampleType: type, predicate: predicate, limit: HKObjectQueryNoLimit,
                                      sortDescriptors: [NSSortDescriptor(key: HKSampleSortIdentifierEndDate, ascending: true)]) { _, samples, error in
                if let error { continuation.resume(throwing: error) } else { continuation.resume(returning: samples ?? []) }
            }
            store.execute(query)
        }
    }

    /// Reads everything since the first Apple Watch night. `progress` gets a label and a fraction of the whole read.
    func load(progress: @escaping (String, Double) -> Void) async throws -> (archive: HealthArchive, counts: [(String, Int)]) {
        guard Self.isAvailable else { throw Failure.unavailable }
        var archive = HealthArchive()
        var counts: [(String, Int)] = []

        progress("Reading sleep", 0)
        let sleep = try await fetch(HKCategoryType(.sleepAnalysis), from: nil, to: nil)
        for case let s as HKCategorySample in sleep where Self.device(s) == 0 {
            archive.sleep.append(SleepSegment(start: s.startDate.timeIntervalSince1970, end: s.endDate.timeIntervalSince1970,
                                              stage: s.value, zone: s.metadata?[HKMetadataKeyTimeZone] as? String))
        }
        counts.append(("Sleep stages", archive.sleep.count))
        guard let first = archive.sleep.filter({ $0.stage != 0 }).map(\.start).min() else {
            throw Failure.noSleep(found: sleep.count)
        }
        let begin = Date(timeIntervalSince1970: first - 4 * 86400)
        let end = Date.now

        // large types are read in slices so that the samples never sit in memory all at once
        let slice: TimeInterval = 120 * 86400
        let steps = Self.quantities.count + 2
        for (k, q) in Self.quantities.enumerated() {
            try Task.checkCancellation()
            var out: [Sample] = []
            var lo = begin
            while lo < end {
                let hi = min(lo.addingTimeInterval(slice), end)
                progress("Reading \(q.name.lowercased())",
                         (Double(k + 1) + lo.timeIntervalSince(begin) / end.timeIntervalSince(begin)) / Double(steps + 1))
                for case let s as HKQuantitySample in try await fetch(HKQuantityType(q.id), from: lo, to: hi) where Self.device(s) == 0 {
                    let e = s.endDate.timeIntervalSince1970
                    // Health does not say when a sample reached the phone, so it counts as known from its end time
                    out.append(Sample(start: s.startDate.timeIntervalSince1970, end: e, created: e, value: s.quantity.doubleValue(for: q.unit)))
                }
                lo = hi
            }
            archive[keyPath: q.path] = out
            counts.append((q.name, out.count))
        }

        progress("Reading steps", Double(steps - 1) / Double(steps + 1))
        var sources: [String: Int] = [:]
        var lo = begin
        while lo < end {
            try Task.checkCancellation()
            let hi = min(lo.addingTimeInterval(slice), end)
            for case let s as HKQuantitySample in try await fetch(HKQuantityType(.stepCount), from: lo, to: hi) {
                guard let kind = Self.device(s) else { continue }
                let id = s.sourceRevision.source.bundleIdentifier
                let source = sources[id] ?? sources.count
                sources[id] = source
                archive.steps.append(StepSample(start: s.startDate.timeIntervalSince1970, end: s.endDate.timeIntervalSince1970,
                                                value: s.quantity.doubleValue(for: .count()), fromPhone: kind == 1, source: source))
            }
            lo = hi
        }
        counts.append(("Steps", archive.steps.count))

        progress("Reading workouts", Double(steps) / Double(steps + 1))
        for case let w as HKWorkout in try await fetch(HKObjectType.workoutType(), from: begin, to: end)
        where w.sourceRevision.source.bundleIdentifier.hasPrefix("com.apple.") {
            archive.workouts.append(WorkoutRecord(start: w.startDate.timeIntervalSince1970, end: w.endDate.timeIntervalSince1970,
                                                  minutes: w.duration / 60))
        }
        counts.append(("Workouts", archive.workouts.count))
        return (archive, counts)
    }
}
