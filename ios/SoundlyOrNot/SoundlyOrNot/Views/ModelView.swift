import SwiftUI

/// The model in use, training a new one on this iPhone, and where the data comes from.
struct ModelView: View {
    @Environment(NightStore.self) private var store

    var body: some View {
        NavigationStack {
            ScrollView {
                GlassEffectContainer(spacing: 18) {
                    VStack(spacing: 18) {
                        ActiveModelCard()
                        TrainCard()
                        if let report = store.report {
                            ReportCard(report: report)
                        }
                        DataCard()
                    }
                    .padding(.horizontal, 16)
                    .padding(.bottom, 28)
                }
            }
            .background { NightBackground() }
            .navigationTitle("Model")
        }
    }
}

private struct FactRow: View {
    let label: String
    let value: String

    var body: some View {
        HStack(alignment: .firstTextBaseline) {
            Text(label).foregroundStyle(.secondary)
            Spacer(minLength: 12)
            Text(value)
                .fontWeight(.semibold)
                .monospacedDigit()
                .multilineTextAlignment(.trailing)
        }
        .font(.subheadline)
        .padding(.vertical, 5)
    }
}

private struct ActiveModelCard: View {
    @Environment(NightStore.self) private var store

    var body: some View {
        @Bindable var store = store
        VStack(alignment: .leading, spacing: 10) {
            Label("Model in use", systemImage: "cpu")
                .font(.headline)
                .foregroundStyle(Theme.lavender)
            if store.builtIn != nil, store.personal != nil {
                Picker("Model", selection: $store.usePersonal) {
                    Text("Built-in").tag(false)
                    Text("Yours").tag(true)
                }
                .pickerStyle(.segmented)
            }
            if let engine = store.engine {
                let m = engine.model
                VStack(spacing: 0) {
                    FactRow(label: "Kind", value: kind(m))
                    FactRow(label: "Fitted on", value: "\(Fmt.count(Double(m.fitted_nights))) nights")
                    FactRow(label: "Up to", value: Night.parser.date(from: m.fitted_through).map(Fmt.fullDate) ?? m.fitted_through)
                    FactRow(label: "Boosted trees", value: Fmt.count(Double(engine.treeCount)))
                    FactRow(label: "Network weights", value: Fmt.count(Double(engine.networkParameterCount)))
                    if let at = m.trained_at {
                        FactRow(label: "Trained", value: at.formatted(date: .abbreviated, time: .shortened))
                    }
                }
            } else {
                Text("This build has no built-in model. Train one from your own nights below.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(20)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassCard(tint: Theme.indigo.opacity(0.22), radius: 32)
    }

    private func kind(_ m: ModelFile) -> String {
        switch m.trained_how {
        case "scratch": "Yours, trained from scratch"
        case "continued": "Yours, continued from built-in"
        default: "Built-in (study participants)"
        }
    }
}

private struct TrainCard: View {
    @Environment(NightStore.self) private var store
    @State private var mode: ChainTrainer.Mode = .scratch

    var body: some View {
        let running = store.trainState == .running
        VStack(alignment: .leading, spacing: 12) {
            Label("Train on this iPhone", systemImage: "bolt.fill")
                .font(.headline)
                .foregroundStyle(Theme.amber)
            Picker("How", selection: $mode) {
                ForEach(ChainTrainer.Mode.allCases) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            .disabled(running || store.builtIn == nil)
            Text(mode == .scratch
                 ? "Learns from your nights only."
                 : "Adds trees to the built-in model, fitted to your nights.")
                .font(.caption)
                .foregroundStyle(.tertiary)

            if running {
                VStack(alignment: .leading, spacing: 8) {
                    ProgressView(value: min(max(store.trainFraction, 0), 1))
                        .tint(Theme.amber)
                    HStack {
                        Text(store.trainLabel)
                        Spacer()
                        Text("\(Int((store.trainFraction * 100).rounded()))%").monospacedDigit()
                    }
                    .font(.caption)
                    .foregroundStyle(.secondary)
                }
                .padding(.top, 2)
                Button(role: .destructive) {
                    store.stopTraining()
                } label: {
                    Label("Stop training", systemImage: "stop.fill")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 8)
                }
                .buttonStyle(.glassProminent)
                .tint(Theme.rose.opacity(0.85))
            } else {
                Button {
                    store.startTraining(store.builtIn == nil ? .scratch : mode)
                } label: {
                    Label(store.personal == nil ? "Start training" : "Train again", systemImage: "play.fill")
                        .font(.headline)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 8)
                }
                .buttonStyle(.glassProminent)
                .tint(Theme.indigo)
                .disabled(!store.canTrain)
                note
            }
        }
        .padding(20)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassCard(radius: 32)
        .animation(.smooth(duration: 0.3), value: running)
    }

    @ViewBuilder
    private var note: some View {
        switch store.trainState {
        case .stopped:
            status("Stopped. Nothing was saved and the model in use is unchanged.", "stop.circle", Theme.rose)
        case .failed(let text):
            status("Training failed: \(text)", "exclamationmark.triangle", Theme.rose)
        case .finished:
            status("Done. Your model is now in use.", "checkmark.circle", Theme.mint)
        default:
            if store.trainingNights < ChainTrainer.minimumNights {
                status(store.source == .demo
                       ? "The demo week has no history to learn from. Connect Apple Health to train."
                       : "Training needs at least \(ChainTrainer.minimumNights) recorded nights; there are \(store.trainingNights) so far.",
                       "info.circle", Theme.sky)
            }
        }
    }

    private func status(_ text: String, _ symbol: String, _ tint: Color) -> some View {
        Label(text, systemImage: symbol)
            .font(.footnote)
            .foregroundStyle(tint)
    }
}

/// Error of the trained model on the nights that were kept aside.
private struct ReportCard: View {
    @Environment(NightStore.self) private var store
    let report: TrainReport
    @State private var confirmDelete = false

    private func error(_ v: Double, _ t: Target) -> String {
        guard v.isFinite else { return "–" }
        return t == .awakenings ? String(format: "%.2f", v) : String(format: "%.0f min", v)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("Check on unseen nights", systemImage: "checkmark.seal.fill")
                .font(.headline)
                .foregroundStyle(Theme.mint)
            Text("Average miss on your \(report.heldOut) most recent nights, which the trial model did not see.")
                .font(.footnote)
                .foregroundStyle(.secondary)
            Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 9) {
                GridRow {
                    Text("").gridColumnAlignment(.leading)
                    Text("Yours")
                    Text("7-night median")
                    if report.builtInError != nil { Text("Built-in") }
                }
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.secondary)
                ForEach(Target.allCases) { t in
                    let j = t.rawValue
                    GridRow {
                        Label(t.title, systemImage: t.symbol)
                            .labelStyle(.titleOnly)
                            .foregroundStyle(t.tint)
                            .gridColumnAlignment(.leading)
                        Text(error(report.newError[j], t))
                            .fontWeight(.bold)
                        Text(error(report.baselineError[j], t))
                            .foregroundStyle(.secondary)
                        if let b = report.builtInError { Text(error(b[j], t)).foregroundStyle(.secondary) }
                    }
                    .font(.subheadline)
                    .monospacedDigit()
                }
            }
            .padding(14)
            .frame(maxWidth: .infinity)
            .background(Theme.wash, in: .rect(cornerRadius: 18))
            Text("Nights inside the 80% range: " + Target.allCases.map { t in
                report.coverage[t.rawValue].isFinite ? "\(Int(report.coverage[t.rawValue].rounded()))%" : "–"
            }.joined(separator: " · "))
                .font(.caption)
                .foregroundStyle(.secondary)
            Text(caveat)
                .font(.caption2)
                .foregroundStyle(.tertiary)
            Button("Delete my model", systemImage: "trash", role: .destructive) { confirmDelete = true }
                .font(.footnote)
                .confirmationDialog("Delete the model trained on this iPhone?", isPresented: $confirmDelete, titleVisibility: .visible) {
                    Button("Delete", role: .destructive) { store.deletePersonalModel() }
                }
        }
        .padding(20)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassCard(radius: 32)
    }

    private var caveat: String {
        var text = "If you took part in the study, the built-in model has already seen these nights."
        if report.mode == ChainTrainer.Mode.continued.rawValue {
            text += " So has a continued model."
        }
        return report.builtInError == nil && report.mode != ChainTrainer.Mode.continued.rawValue ? "" : text
    }

}

private struct DataCard: View {
    @Environment(NightStore.self) private var store
    @State private var showCounts = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label("Data", systemImage: "externaldrive.fill")
                .font(.headline)
                .foregroundStyle(Theme.sky)
            VStack(spacing: 0) {
                FactRow(label: "Source", value: store.source?.name ?? "Not chosen")
                if let s = store.snapshot {
                    FactRow(label: "Nights with a main sleep", value: Fmt.count(Double(s.nights)))
                    if s.source != .demo {
                        FactRow(label: "Usable for training", value: Fmt.count(Double(s.training.count)))
                        FactRow(label: "Calendar", value: s.hasCalendar ? "Connected" : "Not used")
                        FactRow(label: "Last read", value: s.built.formatted(date: .abbreviated, time: .shortened))
                        FactRow(label: "Read and computed in", value: String(format: "%.1f s", s.seconds))
                    }
                }
            }
            if store.isRefreshing {
                ProgressView(value: min(max(store.loadFraction, 0), 1)) {
                    Text(store.loadLabel).font(.caption).foregroundStyle(.secondary)
                }
                .tint(Theme.sky)
            }
            if let s = store.snapshot, !s.counts.isEmpty {
                DisclosureGroup("Records read", isExpanded: $showCounts) {
                    VStack(spacing: 0) {
                        ForEach(s.counts, id: \.self) { c in
                            FactRow(label: c.name, value: Fmt.count(Double(c.count)))
                        }
                    }
                    .padding(.top, 4)
                }
                .font(.subheadline)
                .tint(.secondary)
            }
            if let message = store.message {
                Label(message, systemImage: "exclamationmark.triangle")
                    .font(.footnote)
                    .foregroundStyle(Theme.rose)
            }
            HStack(spacing: 10) {
                Button {
                    Task { await store.refresh() }
                } label: {
                    Label("Refresh", systemImage: "arrow.clockwise")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 4)
                }
                .disabled(store.isRefreshing || store.source == nil)
                Button {
                    store.chooseAgain()
                } label: {
                    Label("Change source", systemImage: "arrow.left.arrow.right")
                        .font(.subheadline.weight(.semibold))
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 4)
                }
                .disabled(store.trainState == .running)
            }
            .buttonStyle(.glass)
            .padding(.top, 4)
        }
        .padding(20)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassCard(radius: 32)
    }
}
