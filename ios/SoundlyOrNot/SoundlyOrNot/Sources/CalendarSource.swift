import EventKit
import Foundation

/// Reads event times from the calendar. Titles are looked at once, on the device, only to decide whether an
/// event is an exam; they are not stored and never reach the model.
struct CalendarSource {
    let store = EKEventStore()

    private static let examPattern = try? NSRegularExpression(
        pattern: "exam|midterm|final|quiz|test\\b|考试|期中|期末|测验", options: [.caseInsensitive])

    func requestAccess() async -> Bool {
        (try? await store.requestFullAccessToEvents()) ?? false
    }

    static var hasAccess: Bool { EKEventStore.authorizationStatus(for: .event) == .fullAccess }

    private static func isExam(_ event: EKEvent) -> Bool {
        if event.calendar?.title.lowercased() == "exams" { return true }
        guard let title = event.title, let re = examPattern else { return false }
        return re.firstMatch(in: title, range: NSRange(title.startIndex..., in: title)) != nil
    }

    /// Fills the calendar part of the archive with events between `from` and `to`.
    func load(into archive: inout HealthArchive, from: Date, to: Date, zone: String) {
        struct Key: Hashable { let start, end: Double }
        var seen = Set<Key>()
        var lo = from
        while lo < to {                                   // EventKit answers at most four years per request
            let hi = min(lo.addingTimeInterval(365 * 86400), to)
            for event in store.events(matching: store.predicateForEvents(withStart: lo, end: hi, calendars: nil)) {
                guard event.status != .canceled, let start = event.startDate else { continue }
                let s = start.timeIntervalSince1970
                let exam = Self.isExam(event)
                if event.isAllDay {
                    if exam { archive.examDays.insert(Day.of(s, zone: zone)) }
                    continue
                }
                let e = (event.endDate ?? start).timeIntervalSince1970
                // the same class is often in two calendars
                if seen.insert(Key(start: s, end: e)).inserted {
                    archive.events.append(CalendarEvent(start: s, end: e, isExam: exam))
                }
            }
            lo = hi
        }
        archive.events.sort { $0.start < $1.start }
        archive.calendarStart = archive.events.first.map { Day.of($0.start, zone: zone) }
    }
}
