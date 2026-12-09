import Foundation

// Sleep records -> sleep sessions -> one main sleep per night, with its labels and quality flags.
// The same rules as the sleep, session and quality stages of data.py, written in Swift.

enum SleepRules {
    static let gapMinutes = 90.0             // asleep segments closer than this belong to one session
    static let minAsleepMinutes = 120.0      // shorter sessions are naps
    static let awakeMergeGapMinutes = 1.0
    static let cutoffMinutes = 600.0         // 22:00, in minutes after local noon
    static let latestOnsetMinutes = 1200.0   // 08:00 the next morning
    static let minCoverageNight = 0.6
    static let minCoverageAwake = 0.8
}

struct SleepSession {
    var onset, offset: Double               // Unix seconds
    var zone: String
    var day: Int                            // the night it belongs to: local date of (onset - 12 h)
    var asleepMinutes: Double
    var stagedMinutes: Double               // core + deep + REM
    var isMain = false
}

/// The main sleep of one night.
struct NightRecord {
    var day: Int
    var zone: String
    var onset, offset: Double               // Unix seconds
    var asleepMinutes: Double               // label 1
    var onsetMinutes: Double                // label 2: minutes after local noon of `day`
    var offsetMinutes: Double               // label 3
    var awakenings: Int                     // label 4 (use only when `validAwake`)
    var wasoMinutes: Double
    var coverage: Double
    var hasStages: Bool
    var awakeRecords: Int
    var validTiming: Bool                   // usable as a forecast target
    var validAwake: Bool                    // the awakening count can be trusted

    /// Labels in model order; the awakening count is NaN when it cannot be trusted.
    var labels: [Double] {
        [asleepMinutes, onsetMinutes, offsetMinutes, validAwake ? Double(awakenings) : .nan]
    }
}

enum SleepBuilder {
    /// Apple Watch stage records only (the caller passes watch records): drops "in bed", exact duplicates and overlaps.
    static func clean(_ raw: [SleepSegment]) -> [SleepSegment] {
        struct Key: Hashable { let start, end: Double; let stage: Int }
        var seen = Set<Key>()
        var kept: [(Int, SleepSegment)] = []
        for (i, s) in raw.enumerated() where (1...5).contains(s.stage) {
            if seen.insert(Key(start: s.start, end: s.end, stage: s.stage)).inserted { kept.append((i, s)) }
        }
        kept.sort { a, b in
            if a.1.start != b.1.start { return a.1.start < b.1.start }
            if a.1.end != b.1.end { return a.1.end < b.1.end }
            return a.0 < b.0
        }
        var out: [SleepSegment] = []
        out.reserveCapacity(kept.count)
        var maxEnd = -Double.infinity
        for (_, s) in kept {
            if s.start >= maxEnd { out.append(s) }      // an overlapping record would double-count sleep
            maxEnd = max(maxEnd, s.end)
        }
        return out
    }

    /// `fallbackZone` is used for records without a time zone.
    static func build(_ raw: [SleepSegment], fallbackZone: String) -> (sessions: [SleepSession], nights: [NightRecord]) {
        let segments = clean(raw)
        let asleep = segments.filter { $0.stage != 2 }

        // ---- sessions
        var sessions: [SleepSession] = []
        var lastZone = fallbackZone
        var i = 0
        while i < asleep.count {
            var j = i + 1
            var maxEnd = asleep[i].end
            var union = (asleep[i].end - asleep[i].start) / 60
            var staged = asleep[i].stage >= 3 ? (asleep[i].end - asleep[i].start) / 60 : 0
            var zone = asleep[i].zone
            while j < asleep.count, (asleep[j].start - maxEnd) / 60 <= SleepRules.gapMinutes {
                let s = asleep[j]
                union += max(s.end - max(s.start, maxEnd), 0) / 60
                if s.stage >= 3 { staged += (s.end - s.start) / 60 }
                if zone == nil { zone = s.zone }
                maxEnd = max(maxEnd, s.end)
                j += 1
            }
            let z = zone ?? lastZone
            lastZone = z
            sessions.append(SleepSession(onset: asleep[i].start, offset: maxEnd, zone: z,
                                         day: Day.of(asleep[i].start - 43200, zone: z),
                                         asleepMinutes: union, stagedMinutes: staged))
            i = j
        }

        // ---- main sleep = the longest session of each night
        var best: [Int: Int] = [:]
        for (k, s) in sessions.enumerated() where s.asleepMinutes >= SleepRules.minAsleepMinutes {
            if let b = best[s.day], sessions[b].asleepMinutes > s.asleepMinutes { continue }
            best[s.day] = k
        }
        for k in best.values { sessions[k].isMain = true }
        let mains = sessions.filter(\.isMain).sorted { $0.onset < $1.onset }
        let onsets = mains.map(\.onset)

        // ---- awake bouts inside each main sleep
        var clipped = [[(Double, Double)]](repeating: [], count: mains.count)
        for a in segments where a.stage == 2 {
            // the main sleep with the latest onset <= the record's start
            var lo = 0, hi = onsets.count
            while lo < hi {
                let mid = (lo + hi) / 2
                if onsets[mid] <= a.start { lo = mid + 1 } else { hi = mid }
            }
            guard lo > 0 else { continue }
            let m = mains[lo - 1]
            guard a.start < m.offset else { continue }
            let s = max(a.start, m.onset), e = min(a.end, m.offset)
            if e > s { clipped[lo - 1].append((s, e)) }
        }

        var nights: [NightRecord] = []
        for (k, m) in mains.enumerated() {
            let records = clipped[k].sorted { $0.0 < $1.0 }
            var bouts: [(Double, Double)] = []
            var maxEnd = -Double.infinity
            for (s, e) in records {
                if bouts.isEmpty || s > maxEnd + SleepRules.awakeMergeGapMinutes * 60 {
                    bouts.append((s, e))
                } else {
                    bouts[bouts.count - 1].1 = max(bouts[bouts.count - 1].1, e)
                }
                maxEnd = max(maxEnd, e)
            }
            // a bout is an awakening only if sleep resumes after it
            let awakenings = bouts.filter { $0.1 < m.offset }.count
            let waso = bouts.reduce(0) { $0 + ($1.1 - $1.0) / 60 }
            let spt = (m.offset - m.onset) / 60
            let coverage = min((m.asleepMinutes + waso) / spt, 1)
            let noon = Day.time(m.day, hour: 12, zone: m.zone)
            let onsetMin = (m.onset - noon) / 60
            let hasStages = m.stagedMinutes > 0
            let validTiming = onsetMin >= SleepRules.cutoffMinutes && onsetMin <= SleepRules.latestOnsetMinutes
                && coverage >= SleepRules.minCoverageNight
            let validAwake = validTiming && coverage >= SleepRules.minCoverageAwake && hasStages && !records.isEmpty
            nights.append(NightRecord(day: m.day, zone: m.zone, onset: m.onset, offset: m.offset,
                                      asleepMinutes: m.asleepMinutes, onsetMinutes: onsetMin,
                                      offsetMinutes: (m.offset - noon) / 60, awakenings: awakenings,
                                      wasoMinutes: waso, coverage: coverage, hasStages: hasStages,
                                      awakeRecords: records.count, validTiming: validTiming, validAwake: validAwake))
        }
        nights.sort { $0.day < $1.day }
        return (sessions, nights)
    }
}
