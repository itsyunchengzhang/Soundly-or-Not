import Charts
import SwiftUI

/// The last seven nights: what was recorded, and (after tapping a night) what the model would have forecast.
struct ReviewView: View {
    @Environment(NightStore.self) private var store

    var body: some View {
        NavigationStack {
            ScrollView {
                GlassEffectContainer(spacing: 14) {
                    VStack(spacing: 14) {
                        if store.history.isEmpty, store.phase == .loading {
                            LoadingCard(label: store.loadLabel, fraction: store.loadFraction)
                        } else if store.history.isEmpty {
                            MissingDataCard(message: store.message ?? "No recorded nights yet.")
                        } else {
                            WeekSummaryCard(nights: store.history)
                            SectionHeading(title: "Night by night")
                            ForEach(store.history) { night in
                                NavigationLink(value: night) {
                                    NightRow(night: night, forecastRun: store.forecast(for: night) != nil)
                                }
                                .buttonStyle(PressableRowStyle())
                            }
                        }
                    }
                    .padding(.horizontal, 16)
                    .padding(.bottom, 28)
                }
            }
            .background { NightBackground() }
            .refreshable { await store.refresh() }
            .navigationTitle("Review")
            .navigationDestination(for: Night.self) { night in
                NightDetailView(night: night)
            }
        }
    }
}

private struct ChartRow: Identifiable {
    let id: String
    let weekday: String
    let hours: Double
}

/// Hours asleep on each of the seven nights, with the week's averages.
struct WeekSummaryCard: View {
    let nights: [Night]          // most recent first

    private var rows: [ChartRow] {
        nights.reversed().compactMap { n in
            guard let t = n.actual?[0] else { return nil }
            return ChartRow(id: n.date, weekday: Fmt.weekday(n.day), hours: t / 60)
        }
    }

    private func mean(_ j: Int) -> Double? {
        let v = nights.compactMap { $0.actual?[j] }
        return v.isEmpty ? nil : v.reduce(0, +) / Double(v.count)
    }

    var body: some View {
        let rows = rows
        let labels = Dictionary(uniqueKeysWithValues: rows.map { ($0.id, $0.weekday) })
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Last \(nights.count) nights")
                    .font(.title3.weight(.bold))
                if let first = nights.last, let last = nights.first {
                    Text("\(Fmt.mediumDay(first.day)) – \(Fmt.mediumDay(last.day))")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            Chart {
                ForEach(rows) { r in
                    BarMark(x: .value("Night", r.id), y: .value("Hours asleep", r.hours), width: .ratio(0.55))
                        .foregroundStyle(LinearGradient(colors: [Theme.lavender, Theme.indigo.opacity(0.75)],
                                                        startPoint: .top, endPoint: .bottom))
                        .cornerRadius(7)
                }
                if let avg = mean(0) {
                    RuleMark(y: .value("Average", avg / 60))
                        .lineStyle(StrokeStyle(lineWidth: 1, dash: [4, 4]))
                        .foregroundStyle(Color.white.opacity(0.45))
                }
            }
            .chartXAxis {
                AxisMarks { value in
                    AxisValueLabel {
                        if let id = value.as(String.self) {
                            Text(labels[id] ?? "")
                        }
                    }
                }
            }
            .chartYAxis {
                AxisMarks(position: .leading, values: [0, 2, 4, 6, 8]) { value in
                    AxisGridLine().foregroundStyle(Color.white.opacity(0.08))
                    AxisValueLabel {
                        if let h = value.as(Double.self) { Text("\(Int(h)) h") }
                    }
                }
            }
            .chartYScale(domain: 0...max((rows.map(\.hours).max() ?? 8) + 0.5, 8))
            .frame(height: 150)
            .accessibilityLabel("Hours asleep on each night")
            HStack(spacing: 10) {
                stat("Avg asleep", mean(0).map(Fmt.duration), Theme.lavender)
                stat("Avg bedtime", mean(1).map(Fmt.clockAfterNoon), Theme.sky)
                stat("Avg wake-up", mean(2).map(Fmt.clockAfterNoon), Theme.amber)
            }
        }
        .padding(20)
        .glassCard(radius: 32)
    }

    private func stat(_ title: String, _ value: String?, _ tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(tint)
            Text(value ?? "–")
                .font(.subheadline.weight(.bold))
                .monospacedDigit()
                .lineLimit(1)
                .minimumScaleFactor(0.7)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .background(Theme.wash, in: .rect(cornerRadius: 16))
    }
}

/// One recorded night in the list.
struct NightRow: View {
    let night: Night
    let forecastRun: Bool

    var body: some View {
        HStack(spacing: 14) {
            VStack(spacing: 0) {
                Text(Fmt.weekday(night.day).uppercased())
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(Theme.lavender)
                Text(Fmt.dayNumber(night.day))
                    .font(.system(size: 26, weight: .bold, design: .rounded))
                    .monospacedDigit()
            }
            .frame(width: 44)
            VStack(alignment: .leading, spacing: 4) {
                if let a = night.actual, let asleep = a[0] {
                    Text("\(Fmt.duration(asleep)) asleep")
                        .font(.headline)
                    Text(detail(a))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                } else {
                    Text("No sleep recorded")
                        .font(.headline)
                }
            }
            Spacer(minLength: 0)
            if forecastRun {
                Image(systemName: "sparkles")
                    .foregroundStyle(Theme.lavender)
                    .accessibilityLabel("Forecast already run")
            }
            Image(systemName: "chevron.right")
                .font(.footnote.weight(.semibold))
                .foregroundStyle(.tertiary)
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassCard(radius: 24)
    }

    private func detail(_ a: [Double?]) -> String {
        var parts: [String] = []
        if let on = a[1], let off = a[2] {
            parts.append("\(Fmt.clockAfterNoon(on)) → \(Fmt.clockAfterNoon(off))")
        }
        if let n = a[3] {
            let k = Int(n.rounded())
            parts.append(k == 1 ? "1 awakening" : "\(k) awakenings")
        }
        return parts.joined(separator: "  ·  ")
    }
}
