import SwiftUI

/// One of the four forecast values, with its 80% range underneath.
struct MetricTile: View {
    let target: Target
    let value: Double
    var range: (lo: Double, hi: Double)?

    var body: some View {
        let parts = target.parts(value)
        VStack(alignment: .leading, spacing: 6) {
            Label(target.title, systemImage: target.symbol)
                .font(.caption.weight(.semibold))
                .foregroundStyle(target.tint)
            HStack(alignment: .firstTextBaseline, spacing: 4) {
                Text(parts.text)
                    .font(.system(size: 28, weight: .bold, design: .rounded))
                    .monospacedDigit()
                if let unit = parts.unit {
                    Text(unit)
                        .font(.footnote.weight(.semibold))
                        .foregroundStyle(.secondary)
                }
            }
            .lineLimit(1)
            .minimumScaleFactor(0.7)
            if let range {
                Text(target.range(range.lo, range.hi))
                    .font(.caption2)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .background(Theme.wash, in: .rect(cornerRadius: 20))
        .accessibilityElement(children: .combine)
    }
}

/// A sleep period drawn on a 21:00 – 11:00 axis. All times are minutes after local noon.
struct SleepSpan: Identifiable {
    let label: String
    let start: Double
    let end: Double
    var startRange: ClosedRange<Double>?
    var endRange: ClosedRange<Double>?
    let color: Color
    var id: String { label }
}

struct SleepWindowBar: View {
    let spans: [SleepSpan]
    private static let axis: ClosedRange<Double> = 540...1380
    private static let ticks: [Double] = [720, 900, 1080, 1260]
    private let labelWidth: CGFloat = 62

    private func x(_ minutes: Double, _ width: CGFloat) -> CGFloat {
        let t = (minutes - Self.axis.lowerBound) / (Self.axis.upperBound - Self.axis.lowerBound)
        return CGFloat(min(max(t, 0), 1)) * width
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(spans) { span in
                HStack(spacing: 8) {
                    Text(span.label)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                        .frame(width: labelWidth, alignment: .leading)
                    GeometryReader { geo in
                        let w = geo.size.width
                        ZStack(alignment: .leading) {
                            Capsule().fill(Color.white.opacity(0.08))
                            if let a = span.startRange, let b = span.endRange {
                                Capsule()
                                    .fill(span.color.opacity(0.28))
                                    .frame(width: max(x(b.upperBound, w) - x(a.lowerBound, w), 6))
                                    .offset(x: x(a.lowerBound, w))
                            }
                            Capsule()
                                .fill(LinearGradient(colors: [span.color.opacity(0.75), span.color],
                                                     startPoint: .leading, endPoint: .trailing))
                                .frame(width: max(x(span.end, w) - x(span.start, w), 6))
                                .offset(x: x(span.start, w))
                        }
                    }
                    .frame(height: 14)
                }
            }
            HStack(spacing: 8) {
                Color.clear.frame(width: labelWidth, height: 1)
                GeometryReader { geo in
                    ForEach(Self.ticks, id: \.self) { tick in
                        Text(Fmt.clockAfterNoon(tick))
                            .font(.caption2)
                            .foregroundStyle(.tertiary)
                            .fixedSize()
                            .position(x: x(tick, geo.size.width), y: 6)
                    }
                }
                .frame(height: 12)
            }
        }
        .accessibilityHidden(true)
    }
}

/// One group of inputs ("Sleep", "Heart", ...) for a given day.
struct InputGroupCard: View {
    @Environment(NightStore.self) private var store
    let group: InputGroup
    let night: Night

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Label(group.title, systemImage: group.icon)
                .font(.headline)
                .foregroundStyle(Theme.lavender)
                .padding(.bottom, 6)
            ForEach(Array(group.items.enumerated()), id: \.element.key) { i, item in
                if i > 0 {
                    Rectangle().fill(Color.white.opacity(0.08)).frame(height: 1)
                }
                HStack(alignment: .firstTextBaseline) {
                    Text(item.label)
                        .foregroundStyle(.secondary)
                    Spacer(minLength: 12)
                    Text(Fmt.input(store.value(item.key, in: night), kind: item.kind))
                        .fontWeight(.semibold)
                        .monospacedDigit()
                        .multilineTextAlignment(.trailing)
                }
                .font(.subheadline)
                .padding(.vertical, 8)
            }
        }
        .padding(18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassCard()
    }
}

struct SectionHeading: View {
    let title: String
    var subtitle: String? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.title3.weight(.bold))
            if let subtitle { Text(subtitle).font(.footnote).foregroundStyle(.secondary) }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.top, 8)
        .padding(.horizontal, 4)
    }
}

/// The grouped inputs plus a button that opens the full list of 79.
struct InputsBlock: View {
    @Environment(NightStore.self) private var store
    let night: Night
    @State private var showAll = false

    var body: some View {
        ForEach(store.groups) { group in
            InputGroupCard(group: group, night: night)
        }
        Button {
            showAll = true
        } label: {
            Label("All \(store.featureNames.count) model inputs", systemImage: "list.bullet.rectangle")
                .font(.subheadline.weight(.semibold))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 6)
        }
        .buttonStyle(.glass)
        .sheet(isPresented: $showAll) {
            AllInputsView(night: night)
        }
    }
}

/// Every model input of one day, with a readable name and unit.
struct AllInputsView: View {
    @Environment(NightStore.self) private var store
    @Environment(\.dismiss) private var dismiss
    let night: Night

    /// Inputs the catalog does not know (a newer model) are listed last under their own name.
    private var sections: [FeatureCatalog.Section] {
        let known = Set(store.featureNames)
        var out = FeatureCatalog.sections.compactMap { s -> FeatureCatalog.Section? in
            let kept = s.entries.filter { known.contains($0.key) }
            return kept.isEmpty ? nil : FeatureCatalog.Section(title: s.title, entries: kept)
        }
        let other = store.featureNames.filter { FeatureCatalog.byKey[$0] == nil }
        if !other.isEmpty {
            out.append(FeatureCatalog.Section(title: "Other", entries: other.map {
                FeatureCatalog.Entry(key: $0, label: $0.replacingOccurrences(of: "_", with: " "), kind: "number")
            }))
        }
        return out
    }

    var body: some View {
        NavigationStack {
            List {
                ForEach(sections) { section in
                    Section(section.title) {
                        ForEach(section.entries, id: \.key) { entry in
                            let value = store.value(entry.key, in: night)
                            HStack(alignment: .firstTextBaseline) {
                                Text(entry.label)
                                Spacer(minLength: 12)
                                Text(Fmt.input(value, kind: entry.kind))
                                    .fontWeight(.semibold)
                                    .monospacedDigit()
                                    .foregroundStyle(value == nil ? .tertiary : .primary)
                                    .multilineTextAlignment(.trailing)
                            }
                            .font(.subheadline)
                        }
                    }
                }
            }
            .navigationTitle("All inputs · \(Fmt.mediumDay(night.day))")
            .toolbarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Done") { dismiss() }
                }
            }
        }
        .presentationDetents([.large])
    }
}
