import SwiftUI

/// One past night: the recorded sleep first; the 22:00 forecast can be run on the device and is then
/// shown next to it.
struct NightDetailView: View {
    @Environment(NightStore.self) private var store
    let night: Night

    private func run() {
        withAnimation(.smooth(duration: 0.5)) {
            _ = store.runForecast(for: night)
        }
    }

    var body: some View {
        let forecast = store.forecast(for: night)
        ScrollView {
            GlassEffectContainer(spacing: 18) {
                VStack(spacing: 18) {
                    SleepCard(night: night, forecast: forecast, seen: store.modelHasSeen(night),
                              personal: store.activeIsPersonal)
                    if forecast != nil {
                        Text("Baseline: the median of the 7 nights before.")
                            .font(.caption2)
                            .foregroundStyle(.tertiary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.horizontal, 6)
                    } else {
                        Button(action: run) {
                            Label("Compare with the 22:00 forecast", systemImage: "sparkles")
                                .font(.subheadline.weight(.semibold))
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 6)
                        }
                        .buttonStyle(.glass)
                    }
                    SectionHeading(title: "What the model knew",
                                   subtitle: "Data available at 22:00 on \(Fmt.mediumDay(night.day))")
                    InputsBlock(night: night)
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 28)
            }
        }
        .background { NightBackground() }
        .navigationTitle(Fmt.mediumDay(night.day))
        .toolbarTitleDisplayMode(.inline)
        .toolbar {
            if forecast != nil {
                ToolbarItem(placement: .primaryAction) {
                    Button("Run again", systemImage: "arrow.clockwise", action: run)
                }
            }
        }
    }
}

/// The recorded night: time asleep, the night as a chart, and the four values. Once the forecast has been
/// run it appears in the same places: a second bar in the chart and a second column of values.
struct SleepCard: View {
    let night: Night
    let forecast: Forecast?
    var seen = false                // the model in use was fitted on this night
    var personal = false

    private func actual(_ t: Target) -> Double? { night.actual?[t.rawValue] }

    private func inRange(_ t: Target) -> Bool? {
        guard let forecast, let a = actual(t) else { return nil }
        return a >= forecast.lo[t.rawValue] && a <= forecast.hi[t.rawValue]
    }

    /// Time asleep against the median of the seven nights before.
    private var comparison: String? {
        guard let a = actual(.asleep), let typical = night.baseline[Target.asleep.rawValue] else { return nil }
        let d = a - typical
        if abs(d) < 5 { return "About the same as the 7 nights before" }
        return "\(Fmt.duration(d)) \(d > 0 ? "more" : "less") than the 7 nights before"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 4) {
                Label("Recorded sleep", systemImage: "moon.stars.fill")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Theme.mint)
                if let a = actual(.asleep) {
                    let parts = Target.asleep.parts(a)
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Text(parts.text)
                            .font(.system(size: 44, weight: .bold, design: .rounded))
                            .monospacedDigit()
                        Text("\(parts.unit ?? "") asleep")
                            .font(.headline)
                            .foregroundStyle(.secondary)
                    }
                    if let comparison {
                        Text(comparison)
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                } else {
                    Text("No sleep was recorded for this night.")
                        .font(.headline)
                }
            }

            NightChart(onset: actual(.fallAsleep), offset: actual(.wakeUp), stages: night.stages, forecast: forecast)

            VStack(spacing: 0) {
                if forecast != nil {
                    HStack(spacing: 0) {
                        Spacer()
                        Text("Recorded").frame(width: MetricRow.column, alignment: .trailing)
                        Text("Forecast").frame(width: MetricRow.column, alignment: .trailing)
                    }
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .padding(.bottom, 2)
                    .transition(.opacity)
                }
                ForEach(Target.allCases) { t in
                    if t != .asleep || forecast != nil {
                        Rectangle().fill(Color.white.opacity(0.08)).frame(height: 1)
                    }
                    MetricRow(target: t, actual: actual(t), baseline: night.baseline[t.rawValue],
                              forecast: forecast.map { ($0.mid[t.rawValue], $0.lo[t.rawValue], $0.hi[t.rawValue]) },
                              inRange: inRange(t))
                }
            }

            if forecast != nil {
                let judged = Target.allCases.compactMap(inRange)
                Label("\(judged.filter { $0 }.count) of \(judged.count) recorded values inside the forecast's 80% range",
                      systemImage: "sparkles")
                    .font(.footnote.weight(.medium))
                    .foregroundStyle(Theme.lavender)
                    .transition(.opacity)
                if seen {
                    Label(personal
                          ? "Not a fair test: your model was trained on this night, so it has already seen the answer. Switch to Built-in under Model, or look at the held-out check there."
                          : "Not a fair test: the model in use was fitted on this night, so it has already seen the answer.",
                          systemImage: "exclamationmark.triangle.fill")
                        .font(.caption)
                        .foregroundStyle(Theme.amber)
                        .fixedSize(horizontal: false, vertical: true)
                        .transition(.opacity)
                }
            }
        }
        .padding(20)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassCard(tint: Theme.indigo.opacity(0.22), radius: 32)
    }
}

/// One of the four values: recorded, and next to it the forecast once it has been run.
private struct MetricRow: View {
    static let column: CGFloat = 94
    let target: Target
    let actual: Double?
    let baseline: Double?
    let forecast: (mid: Double, lo: Double, hi: Double)?
    let inRange: Bool?

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(alignment: .firstTextBaseline, spacing: 0) {
                Label(target.title, systemImage: target.symbol)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(target.tint)
                    .lineLimit(1)
                Spacer(minLength: 6)
                value(actual.map(target.plain) ?? "–", .primary)
                    .frame(width: forecast == nil ? nil : Self.column, alignment: .trailing)
                if let forecast {
                    value(target.plain(forecast.mid), Theme.lavender)
                        .frame(width: Self.column, alignment: .trailing)
                        .transition(.opacity.combined(with: .move(edge: .trailing)))
                }
            }
            if let forecast {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    if let inRange {
                        Image(systemName: inRange ? "checkmark.circle.fill" : "exclamationmark.circle.fill")
                            .foregroundStyle(inRange ? Theme.mint : Theme.amber)
                    }
                    if let actual {
                        Text("Off by \(target.miss(forecast.mid, actual))" + (baseline.map { " · baseline \(target.miss($0, actual))" } ?? ""))
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 6)
                    Text(target.range(forecast.lo, forecast.hi))
                        .foregroundStyle(.tertiary)
                }
                .font(.caption2)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
                .transition(.opacity)
            }
        }
        .padding(.vertical, 10)
        .accessibilityElement(children: .combine)
    }

    private func value(_ text: String, _ style: some ShapeStyle) -> some View {
        Text(text)
            .font(.callout.weight(.bold))
            .monospacedDigit()
            .foregroundStyle(style)
            .lineLimit(1)
            .minimumScaleFactor(0.7)
    }
}

/// The night on a time axis: sleep stages by depth (or one bar when the stages are not known),
/// and under it the forecast sleep window with its 80% range.
struct NightChart: View {
    let onset: Double?              // minutes after local noon
    let offset: Double?
    let stages: [[Double]]?         // [start, end, HealthKit stage]
    let forecast: Forecast?

    /// Whole hours around the recorded night (90 minutes of margin), widened if the forecast reaches further.
    private var axis: ClosedRange<Double> {
        guard let onset, let offset else { return 540...1380 }
        var lo = onset - 90, hi = offset + 90
        if let forecast {
            lo = min(lo, min(forecast.lo[1], forecast.hi[1]) - 20)
            hi = max(hi, max(forecast.lo[2], forecast.hi[2]) + 20)
        }
        return (lo / 60).rounded(.down) * 60...(hi / 60).rounded(.up) * 60
    }

    /// Every second or third hour, on even clock hours.
    private var ticks: [Double] {
        let step = axis.upperBound - axis.lowerBound > 600 ? 180.0 : 120.0
        return Array(stride(from: (axis.lowerBound / step).rounded(.up) * step, through: axis.upperBound, by: step))
    }
    private static let deep = Color(red: 0.42, green: 0.44, blue: 1.00)
    /// Rows from the top: awake, REM, core, deep.
    private static let rows: [(name: String, color: Color, stages: Set<Int>)] = [
        ("Awake", Theme.amber, [2]), ("REM", Theme.mint, [5]), ("Core", Theme.sky, [1, 3]), ("Deep", deep, [4]),
    ]

    private func x(_ minutes: Double, _ width: CGFloat) -> CGFloat {
        let t = (minutes - axis.lowerBound) / (axis.upperBound - axis.lowerBound)
        return CGFloat(min(max(t, 0), 1)) * width
    }

    private var hasStages: Bool { !(stages ?? []).isEmpty }

    private func minutes(_ row: Int) -> Double {
        (stages ?? []).filter { Self.rows[row].stages.contains(Int($0[2])) }.reduce(0) { $0 + $1[1] - $1[0] }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            // fall-asleep and wake-up times over the ends of the night
            GeometryReader { geo in
                if let onset, let offset {
                    let a = x(onset, geo.size.width), b = x(offset, geo.size.width)
                    let gap = max(46 - (b - a), 0) / 2          // keep the two labels apart on a short night
                    endLabel("moon.fill", onset, Theme.sky).position(x: min(max(a - gap, 22), geo.size.width - 22), y: 8)
                    endLabel("sun.max.fill", offset, Theme.amber).position(x: min(max(b + gap, 22), geo.size.width - 22), y: 8)
                }
            }
            .frame(height: 16)

            Canvas { context, size in
                let track = Path(roundedRect: CGRect(origin: .zero, size: size), cornerRadius: 10)
                context.fill(track, with: .color(.white.opacity(0.06)))
                for tick in ticks {
                    let line = CGRect(x: x(tick, size.width), y: 0, width: 1, height: size.height)
                    context.fill(Path(line), with: .color(.white.opacity(0.07)))
                }
                if hasStages {
                    let rowHeight = (size.height - 8) / CGFloat(Self.rows.count)
                    for segment in stages ?? [] {
                        guard let row = Self.rows.firstIndex(where: { $0.stages.contains(Int(segment[2])) }) else { continue }
                        let a = x(segment[0], size.width), b = x(segment[1], size.width)
                        let rect = CGRect(x: a, y: 4 + CGFloat(row) * rowHeight + 1.5, width: max(b - a, 1.5), height: rowHeight - 3)
                        context.fill(Path(roundedRect: rect, cornerRadius: 2.5), with: .color(Self.rows[row].color))
                    }
                } else if let onset, let offset {
                    let a = x(onset, size.width), b = x(offset, size.width)
                    let rect = CGRect(x: a, y: size.height / 2 - 9, width: max(b - a, 6), height: 18)
                    context.fill(Path(roundedRect: rect, cornerRadius: 9), with: .color(Theme.mint))
                }
            }
            .frame(height: hasStages ? 72 : 34)

            if let forecast {
                GeometryReader { geo in
                    let w = geo.size.width
                    let lo = min(forecast.lo[1], forecast.hi[1]), hi = max(forecast.lo[2], forecast.hi[2])
                    ZStack(alignment: .leading) {
                        Capsule().fill(Color.white.opacity(0.06))
                        Capsule().fill(Theme.lavender.opacity(0.28))
                            .frame(width: max(x(hi, w) - x(lo, w), 6))
                            .offset(x: x(lo, w))
                        Capsule().fill(Theme.lavender)
                            .frame(width: max(x(forecast.mid[2], w) - x(forecast.mid[1], w), 6))
                            .offset(x: x(forecast.mid[1], w))
                    }
                }
                .frame(height: 12)
                .transition(.opacity.combined(with: .scale(scale: 0.9, anchor: .top)))
            }

            GeometryReader { geo in
                ForEach(ticks, id: \.self) { tick in
                    Text(Fmt.clockAfterNoon(tick))
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                        .fixedSize()
                        .position(x: min(max(x(tick, geo.size.width), 15), geo.size.width - 15), y: 6)
                }
            }
            .frame(height: 12)

            // legend
            HStack(spacing: 10) {
                if hasStages {
                    ForEach(Self.rows.indices.reversed(), id: \.self) { i in
                        key(Self.rows[i].color, "\(Self.rows[i].name) \(Fmt.shortDuration(minutes(i)))")
                    }
                } else {
                    key(Theme.mint, "Recorded")
                }
            }
            .font(.caption2)
            .foregroundStyle(.secondary)
            .lineLimit(1)
            .minimumScaleFactor(0.6)
            if forecast != nil {
                key(Theme.lavender, "Forecast sleep window; lighter = its 80% range")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .transition(.opacity)
            }
        }
        .accessibilityHidden(true)
    }

    private func endLabel(_ symbol: String, _ minutes: Double, _ color: Color) -> some View {
        HStack(spacing: 3) {
            Image(systemName: symbol).foregroundStyle(color)
            Text(Fmt.clockAfterNoon(minutes)).monospacedDigit()
        }
        .font(.caption2.weight(.semibold))
        .fixedSize()
    }

    private func key(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 4) {
            Circle().fill(color).frame(width: 7, height: 7)
            Text(text)
        }
    }
}
