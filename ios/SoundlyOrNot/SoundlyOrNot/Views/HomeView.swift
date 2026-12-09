import SwiftUI

/// "Tonight": today's inputs, and from 22:00 the forecast for the coming night.
struct HomeView: View {
    @Environment(NightStore.self) private var store
    @State private var parity: Double?

    var body: some View {
        @Bindable var store = store
        NavigationStack {
            TimelineView(.periodic(from: .now, by: 20)) { timeline in
                page(now: timeline.date)
                    .task(id: store.forecastIsOpen(at: timeline.date)) { await store.refreshIfStale() }
            }
            .navigationTitle("Tonight")
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Menu {
                        Picker("Clock", selection: $store.clock) {
                            ForEach(DemoClock.allCases) { Text($0.rawValue).tag($0) }
                        }
                    } label: {
                        Label("Demo clock", systemImage: store.clock == .real ? "clock" : "clock.badge.checkmark")
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func page(now: Date) -> some View {
        let open = store.forecastIsOpen(at: now)
        ScrollView {
            GlassEffectContainer(spacing: 18) {
                VStack(spacing: 18) {
                    if let today = store.today {
                        dateLine(today)
                        if open {
                            ForecastHero(night: today)
                                .transition(.scale(scale: 0.96).combined(with: .opacity))
                        } else {
                            WaitingHero(minutes: store.minutesUntilForecast(at: now),
                                        progress: Double(store.minuteOfDay(at: now)) / Double(NightStore.forecastHour * 60))
                                .transition(.scale(scale: 0.96).combined(with: .opacity))
                        }
                        SectionHeading(title: "Today's data",
                                       subtitle: open ? "What the forecast was made from" : "What the forecast will be made from at 22:00")
                        InputsBlock(night: today)
                        footnote
                    } else if store.phase == .loading {
                        LoadingCard(label: store.loadLabel, fraction: store.loadFraction)
                    } else {
                        MissingDataCard(message: store.message ?? "No nights to show yet.")
                    }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 28)
            }
        }
        .background { NightBackground() }
        .animation(.smooth(duration: 0.5), value: open)
        .refreshable { await store.refresh() }
        .task(id: store.snapshot?.built) { parity = store.parityGap() }
    }

    private func dateLine(_ today: Night) -> some View {
        HStack {
            Text(Fmt.longDay(today.day))
                .font(.headline)
                .foregroundStyle(.secondary)
            Spacer()
            Text(store.source?.badge ?? "")
                .font(.caption2.weight(.bold))
                .kerning(0.6)
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .glassEffect()
        }
        .padding(.horizontal, 4)
    }

    @ViewBuilder
    private var footnote: some View {
        if store.engine != nil {
            VStack(spacing: 4) {
                if let parity, parity.isFinite {
                    Text(String(format: "Same as the model run in Python (largest difference %.4f min).", parity))
                }
                if store.source == .health { Text("Pull down to refresh.") }
            }
            .font(.caption2)
            .foregroundStyle(.tertiary)
            .multilineTextAlignment(.center)
            .padding(.top, 6)
        }
    }
}

/// While the records are being read and the inputs computed.
struct LoadingCard: View {
    let label: String
    let fraction: Double

    var body: some View {
        VStack(spacing: 14) {
            ProgressView(value: min(max(fraction, 0), 1))
                .tint(Theme.lavender)
            Text(label.isEmpty ? "Getting ready" : label)
                .font(.subheadline.weight(.semibold))
        }
        .frame(maxWidth: .infinity)
        .padding(24)
        .glassCard()
    }
}

/// Before 22:00.
struct WaitingHero: View {
    let minutes: Int
    let progress: Double

    var body: some View {
        VStack(spacing: 16) {
            ZStack {
                Circle().stroke(Color.white.opacity(0.10), lineWidth: 8)
                Circle()
                    .trim(from: 0, to: min(max(progress, 0.02), 1))
                    .stroke(LinearGradient(colors: [Theme.sky, Theme.lavender], startPoint: .top, endPoint: .bottom),
                            style: StrokeStyle(lineWidth: 8, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                Image(systemName: "moon.zzz.fill")
                    .font(.system(size: 42))
                    .foregroundStyle(LinearGradient(colors: [.white, Theme.lavender], startPoint: .top, endPoint: .bottom))
                    .symbolEffect(.breathe)
            }
            .frame(width: 118, height: 118)
            .padding(.top, 4)
            VStack(spacing: 6) {
                Text("Come back at 22:00")
                    .font(.title2.weight(.bold))
                Text("Tonight's forecast opens in \(Fmt.duration(Double(minutes))). Today's data is still coming in.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(24)
        .glassCard(radius: 32)
    }
}

/// From 22:00: the four forecast values for the coming night.
struct ForecastHero: View {
    @Environment(NightStore.self) private var store
    let night: Night

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Tonight's forecast")
                        .font(.title2.weight(.bold))
                    Text("Made at 22:00 from today's data")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                Spacer()
                Image(systemName: "sparkles")
                    .font(.title2)
                    .foregroundStyle(Theme.lavender)
                    .symbolEffect(.pulse)
            }
            if let f = store.forecast(for: night) {
                LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible())], spacing: 12) {
                    ForEach(Target.allCases) { t in
                        MetricTile(target: t, value: f.mid[t.rawValue], range: (f.lo[t.rawValue], f.hi[t.rawValue]))
                    }
                }
                SleepWindowBar(spans: [
                    SleepSpan(label: "Forecast", start: f.mid[1], end: f.mid[2],
                              startRange: min(f.lo[1], f.hi[1])...max(f.lo[1], f.hi[1]),
                              endRange: min(f.lo[2], f.hi[2])...max(f.lo[2], f.hi[2]),
                              color: Theme.lavender)
                ])
                Text("The smaller numbers are each value's 80% range.")
                    .font(.caption2)
                    .foregroundStyle(.tertiary)
            } else if store.engine == nil {
                Text("This build has no built-in model. Train one from your own nights in the Model tab.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .padding(.vertical, 12)
            } else {
                ProgressView()
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 30)
            }
        }
        .padding(20)
        .glassCard(tint: Theme.indigo.opacity(0.30), radius: 32)
        .task(id: store.forecast(for: night) == nil) {
            if store.forecast(for: night) == nil { store.runForecast(for: night) }
        }
    }
}

struct MissingDataCard: View {
    let message: String

    var body: some View {
        VStack(spacing: 10) {
            Image(systemName: "tray")
                .font(.largeTitle)
                .foregroundStyle(.secondary)
            Text("No data to show")
                .font(.headline)
            Text(message)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(24)
        .glassCard()
    }
}
