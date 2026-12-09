import SwiftUI

enum Theme {
    static let lavender = Color(red: 0.69, green: 0.64, blue: 1.00)
    static let indigo = Color(red: 0.36, green: 0.33, blue: 0.90)
    static let sky = Color(red: 0.45, green: 0.72, blue: 1.00)
    static let amber = Color(red: 1.00, green: 0.74, blue: 0.42)
    static let rose = Color(red: 1.00, green: 0.56, blue: 0.72)
    static let mint = Color(red: 0.45, green: 0.90, blue: 0.72)
    static let cardRadius: CGFloat = 28
    static let wash = Color.white.opacity(0.07)
}

extension View {
    /// A Liquid Glass surface with the app's corner radius.
    func glassCard(tint: Color? = nil, radius: CGFloat = Theme.cardRadius, interactive: Bool = false) -> some View {
        glassEffect(Glass.regular.tint(tint).interactive(interactive), in: .rect(cornerRadius: radius))
    }

    /// Keeps taps aimed at the floating tab bar from reaching the content that scrolls beneath it.
    func tabBarShield() -> some View {
        modifier(TabBarShield())
    }
}

/// The tab bar floats over scrolling content, so a row or button can sit right under it.
/// This puts a strip that swallows taps over the tab bar's band (the bottom safe area plus a small margin),
/// above the content and below the bar itself.
private struct TabBarShield: ViewModifier {
    func body(content: Content) -> some View {
        content.overlay {
            GeometryReader { proxy in
                let height = proxy.safeAreaInsets.bottom + 10
                Color.clear
                    .contentShape(.rect)
                    .onTapGesture {}
                    .frame(height: height)
                    .frame(maxHeight: .infinity, alignment: .bottom)
                    .offset(y: proxy.safeAreaInsets.bottom)
            }
            .accessibilityHidden(true)
        }
    }
}

/// Press feedback for a tappable glass row. The row's glass is not interactive, so the button is its only tap handler.
struct PressableRowStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .contentShape(.rect(cornerRadius: 24))
            .opacity(configuration.isPressed ? 0.72 : 1)
            .scaleEffect(configuration.isPressed ? 0.975 : 1)
            .animation(.snappy(duration: 0.18), value: configuration.isPressed)
    }
}

/// Night sky behind every screen: a soft mesh of indigo and violet with a few fixed stars.
struct NightBackground: View {
    var body: some View {
        ZStack {
            MeshGradient(
                width: 3, height: 3,
                points: [
                    [0.0, 0.0], [0.5, 0.0], [1.0, 0.0],
                    [0.0, 0.42], [0.62, 0.36], [1.0, 0.5],
                    [0.0, 1.0], [0.45, 1.0], [1.0, 1.0],
                ],
                colors: [
                    Color(red: 0.05, green: 0.06, blue: 0.20), Color(red: 0.10, green: 0.08, blue: 0.30), Color(red: 0.20, green: 0.10, blue: 0.38),
                    Color(red: 0.04, green: 0.10, blue: 0.26), Color(red: 0.24, green: 0.16, blue: 0.52), Color(red: 0.10, green: 0.07, blue: 0.26),
                    Color(red: 0.02, green: 0.03, blue: 0.09), Color(red: 0.05, green: 0.09, blue: 0.22), Color(red: 0.03, green: 0.03, blue: 0.10),
                ]
            )
            Canvas { context, size in
                var seed: UInt64 = 7
                func next() -> Double {
                    seed = seed &* 6364136223846793005 &+ 1442695040888963407
                    return Double((seed >> 33) % 10_000) / 10_000
                }
                for _ in 0..<110 {
                    let x = next() * size.width, y = next() * size.height * 0.8
                    let d = 0.6 + next() * 1.5
                    context.fill(Path(ellipseIn: CGRect(x: x, y: y, width: d, height: d)),
                                 with: .color(.white.opacity(0.12 + next() * 0.5)))
                }
            }
        }
        .ignoresSafeArea()
    }
}

extension Target {
    var title: String {
        switch self {
        case .asleep: "Time asleep"
        case .fallAsleep: "Fall asleep"
        case .wakeUp: "Wake up"
        case .awakenings: "Awakenings"
        }
    }

    var symbol: String {
        switch self {
        case .asleep: "bed.double.fill"
        case .fallAsleep: "moon.zzz.fill"
        case .wakeUp: "sunrise.fill"
        case .awakenings: "eye.fill"
        }
    }

    var tint: Color {
        switch self {
        case .asleep: Theme.lavender
        case .fallAsleep: Theme.sky
        case .wakeUp: Theme.amber
        case .awakenings: Theme.rose
        }
    }

    /// Large value and its small unit, e.g. ("7 h 14", "min"), ("01:10", nil), ("6", "times").
    func parts(_ v: Double) -> (text: String, unit: String?) {
        guard v.isFinite else { return ("–", nil) }
        switch self {
        case .asleep:
            let m = max(Int(v.rounded()), 0)
            return m < 60 ? ("\(m)", "min") : ("\(m / 60) h \(String(format: "%02d", m % 60))", "min")
        case .fallAsleep, .wakeUp: return (Fmt.clockAfterNoon(v), nil)
        case .awakenings: return ("\(max(Int(v.rounded()), 0))", "times")
        }
    }

    func plain(_ v: Double) -> String {
        guard v.isFinite else { return "–" }
        return switch self {
        case .asleep: Fmt.duration(v)
        case .fallAsleep, .wakeUp: Fmt.clockAfterNoon(v)
        case .awakenings: "\(max(Int(v.rounded()), 0))"
        }
    }

    func range(_ lo: Double, _ hi: Double) -> String {
        guard lo.isFinite, hi.isFinite else { return "–" }
        return switch self {
        case .asleep: "\(Fmt.shortDuration(lo)) – \(Fmt.shortDuration(hi))"
        case .fallAsleep, .wakeUp: "\(Fmt.clockAfterNoon(lo)) – \(Fmt.clockAfterNoon(hi))"
        case .awakenings: "\(max(Int(lo.rounded()), 0)) – \(max(Int(hi.rounded()), 0))"
        }
    }

    /// Size of the miss between two values of this target.
    func miss(_ a: Double, _ b: Double) -> String {
        switch self {
        case .awakenings: String(format: "%.1f", abs(a - b))
        default: Fmt.duration(abs(a - b))
        }
    }
}
