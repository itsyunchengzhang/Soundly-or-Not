import SwiftUI

/// First run (and "change source" later): says what is read and asks where the nights should come from.
struct OnboardingView: View {
    @Environment(NightStore.self) private var store

    var body: some View {
        ZStack {
            NightBackground()
            ScrollView {
                VStack(spacing: 22) {
                    Image(systemName: "moon.stars.fill")
                        .font(.system(size: 64))
                        .foregroundStyle(LinearGradient(colors: [.white, Theme.lavender], startPoint: .top, endPoint: .bottom))
                        .symbolEffect(.breathe)
                        .padding(.top, 36)
                    VStack(spacing: 8) {
                        Text("Soundly or Not")
                            .font(.largeTitle.weight(.bold))
                        Text("A forecast of tonight's sleep, made at 22:00 from what your Apple Watch and your calendar already know.")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.center)
                    }
                    GlassEffectContainer(spacing: 12) {
                        VStack(spacing: 12) {
                            row("heart.text.square.fill", Theme.rose, "Apple Health",
                                "Sleep stages, heart rate and its variability, steps, active energy, exercise, daylight, breathing rate, blood oxygen, wrist temperature and workouts. Read only: the app never writes to Health.")
                            row("calendar", Theme.sky, "Calendar",
                                "When events start and end, and whether one is an exam. Event titles are not stored and never reach the model.")
                            row("lock.shield.fill", Theme.mint, "Stays on this iPhone",
                                "The inputs are computed here, the model runs here, and a model you train is trained here. Nothing is uploaded.")
                        }
                    }
                    VStack(spacing: 12) {
                        Button {
                            Task { await store.choose(.health) }
                        } label: {
                            Label("Connect Health and Calendar", systemImage: "heart.fill")
                                .font(.headline)
                                .frame(maxWidth: .infinity)
                                .padding(.vertical, 8)
                        }
                        .buttonStyle(.glassProminent)
                        .tint(Theme.indigo)
                        .disabled(!HealthKitSource.isAvailable || store.isAsking)
                        if store.isAsking {
                            ProgressView("Waiting for the Health permission sheet")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        if let problem = store.askProblem {
                            Text(problem)
                                .font(.caption)
                                .foregroundStyle(Theme.amber)
                                .multilineTextAlignment(.center)
                        }
                        if !HealthKitSource.isAvailable {
                            Text("Apple Health is not available on this device.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        if NightStore.archiveFolder != nil {
                            secondary("Use the developer archive", "externaldrive.fill") { await store.choose(.archive) }
                        }
                        if store.hasDemoWeek {
                            secondary("Look around with a demo week", "sparkles") { await store.choose(.demo) }
                        }
                        if store.snapshot != nil {
                            Button("Keep the current source") { store.cancelChoosing() }
                                .font(.subheadline)
                                .padding(.top, 4)
                        }
                    }
                    Text("iOS asks for each permission once. You can change them later in Settings.")
                        .font(.caption2)
                        .foregroundStyle(.tertiary)
                        .multilineTextAlignment(.center)
                }
                .padding(.horizontal, 20)
                .padding(.bottom, 32)
            }
        }
    }

    private func secondary(_ title: String, _ symbol: String, _ action: @escaping () async -> Void) -> some View {
        Button {
            Task { await action() }
        } label: {
            Label(title, systemImage: symbol)
                .font(.subheadline.weight(.semibold))
                .frame(maxWidth: .infinity)
                .padding(.vertical, 6)
        }
        .buttonStyle(.glass)
    }

    private func row(_ symbol: String, _ tint: Color, _ title: String, _ text: String) -> some View {
        HStack(alignment: .top, spacing: 14) {
            Image(systemName: symbol)
                .font(.title2)
                .foregroundStyle(tint)
                .frame(width: 34)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.headline)
                Text(text).font(.footnote).foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .glassCard(radius: 24)
    }
}
