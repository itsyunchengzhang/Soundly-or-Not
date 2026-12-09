import SwiftUI

struct RootView: View {
    @State private var store = NightStore()
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        TabView {
            Tab("Tonight", systemImage: "moon.stars.fill") {
                HomeView()
                    .tabBarShield()
            }
            Tab("Review", systemImage: "chart.bar.xaxis") {
                ReviewView()
                    .tabBarShield()
            }
            Tab("Model", systemImage: "cpu") {
                ModelView()
                    .tabBarShield()
            }
        }
        .tint(Theme.lavender)
        .fullScreenCover(isPresented: Binding(get: { store.phase == .onboarding }, set: { _ in })) {
            OnboardingView()
                .environment(store)
                .fontDesign(.rounded)
                .preferredColorScheme(.dark)
        }
        .environment(store)
        .fontDesign(.rounded)
        .preferredColorScheme(.dark)
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { Task { await store.refreshIfStale() } }
        }
    }
}
