import Foundation

/// The four quantities forecast each night, in the order used by the model.
enum Target: Int, CaseIterable, Identifiable {
    case asleep, fallAsleep, wakeUp, awakenings
    var id: Int { rawValue }
}

/// One forecast: the central value and an 80% interval for each target
/// (minutes asleep, minutes after noon, minutes after noon, count).
struct Forecast: Equatable {
    var mid: [Double]
    var lo: [Double]
    var hi: [Double]
    /// Output of stage 1 alone (boosted trees), kept for the "how it was computed" view.
    var stage1: [Double]
    var milliseconds: Double = 0
}

/// A fitted model: bundled as model.json or trained on the device.
struct ModelFile: Codable {
    struct Prep: Codable { var med, mu, sd: [Double] }
    struct Trees: Codable {
        var baseline: Double
        var start, feat, left, right, mgl, leaf: [Int]
        var thr, val: [Double]
    }
    struct Linear: Codable {
        var coef: [Double]
        var intercept, s, g_mean, g_std: Double
    }
    struct Net: Codable {
        var w1, w2, w3: [[Double]]
        var b1, b2, b3: [Double]
    }
    struct SCSN: Codable {
        var tau: Double
        var scale: [Double]
        var nets: [Net]
    }
    var version: Int
    var fitted_nights: Int
    var fitted_through: String
    var features: [String]
    var first_event_feature: Int
    var prep: Prep
    var gb: [Trees]
    var lin: [Linear]
    var scsn: SCSN
    /// Only in models trained on the device: "scratch" or "continued", and when.
    var trained_how: String?
    var trained_at: Date?
}

/// Runs the whole chain on the device:
/// boosted trees, then the average of a linear correction and a schedule-constrained network (SCSN).
struct ForecastEngine {
    let model: ModelFile
    private static let unit: [Double] = [60, 60, 60, 1]      // minutes per model unit (hours, hours, hours, count)

    init(model: ModelFile) { self.model = model }

    init(url: URL) throws {
        model = try JSONDecoder().decode(ModelFile.self, from: Data(contentsOf: url))
    }

    var treeCount: Int { model.gb.reduce(0) { $0 + $1.start.count } }
    var networkParameterCount: Int {
        model.scsn.nets.reduce(0) { total, n in
            total + n.w1.count * (n.w1.first?.count ?? 0) + n.b1.count
                + n.w2.count * (n.w2.first?.count ?? 0) + n.b2.count
                + n.w3.count * (n.w3.first?.count ?? 0) + n.b3.count
        }
    }

    /// `x`: the 79 inputs known at 22:00, in the model's feature order; `nil` marks a missing value.
    func predict(_ x: [Double?]) -> Forecast {
        let clock = ContinuousClock()
        let begin = clock.now

        // stage 1: one leaf value per tree, missing values follow the branch learnt in training
        let g = model.gb.map { Self.trees($0, x) }

        // shared preprocessing: median imputation, standardization
        let p = model.prep
        var z = [Double](repeating: 0, count: x.count)
        for i in x.indices { z[i] = ((x[i] ?? p.med[i]) - p.mu[i]) / p.sd[i] }

        // stage 2a: robust linear correction on inputs clipped to +-5 sd, plus the stage-1 output
        var linear = [Double](repeating: 0, count: 4)
        for j in 0..<4 {
            let l = model.lin[j]
            var acc = l.intercept
            for i in z.indices { acc += l.coef[i] * min(max(z[i], -5), 5) }
            acc += l.coef[z.count] * (g[j] - l.g_mean) / l.g_std
            linear[j] = l.s * acc
        }

        // stage 2b: SCSN, anchored on the stage-1 output; three seeds averaged
        let anchor = (0..<4).map { g[$0] / Self.unit[$0] }
        let firstRaw = x[model.first_event_feature]
        var q = [[Double]](repeating: [0, 0, 0], count: 4)
        for net in model.scsn.nets {
            let o = Self.scsn(net, z, anchor, firstRaw.map { $0 + 12 }, model.scsn)
            for j in 0..<4 { for k in 0..<3 { q[j][k] += o[j][k] * Self.unit[j] / Double(model.scsn.nets.count) } }
        }
        for j in 0..<4 { q[j].sort() }

        // final = stage 1 + the average of the two corrections; interval widths come from SCSN
        var f = Forecast(mid: [], lo: [], hi: [], stage1: g)
        for j in 0..<4 {
            let mid = g[j] + 0.5 * linear[j] + 0.5 * (q[j][1] - g[j])
            f.mid.append(mid)
            f.lo.append(mid - (q[j][1] - q[j][0]))
            f.hi.append(mid + (q[j][2] - q[j][1]))
        }
        let d = clock.now - begin
        f.milliseconds = Double(d.components.seconds) * 1000 + Double(d.components.attoseconds) / 1e15
        return f
    }

    private static func trees(_ t: ModelFile.Trees, _ x: [Double?]) -> Double {
        var sum = t.baseline
        for root in t.start {
            var n = root
            while t.leaf[n] == 0 {
                if let v = x[t.feat[n]] {
                    n = v <= t.thr[n] ? t.left[n] : t.right[n]
                } else {
                    n = t.mgl[n] == 1 ? t.left[n] : t.right[n]
                }
            }
            sum += t.val[n]
        }
        return sum
    }

    private static func gelu(_ v: Double) -> Double { 0.5 * v * (1 + erf(v / 2.0.squareRoot())) }
    private static func softplus(_ v: Double) -> Double { v > 30 ? v : log1p(exp(v)) }

    private static func dense(_ w: [[Double]], _ b: [Double], _ v: [Double]) -> [Double] {
        var out = b
        for r in w.indices {
            var acc = 0.0
            let row = w[r]
            for c in row.indices { acc += row[c] * v[c] }
            out[r] += acc
        }
        return out
    }

    /// Returns [target][10%, 50%, 90%] in model units (hours / count).
    private static func scsn(_ n: ModelFile.Net, _ z: [Double], _ a: [Double], _ first: Double?,
                             _ cfg: ModelFile.SCSN) -> [[Double]] {
        let h = dense(n.w2, n.b2, dense(n.w1, n.b1, z).map(gelu)).map(gelu)
        let o = dense(n.w3, n.b3, h)
        let onset = a[1] + o[1]
        let natural = a[2] + o[2]
        var wake = natural
        if let first {
            // the wake-up cannot be much later than (first event - preparation time): a soft minimum of the two
            let lead = 0.25 + softplus(o[4] + 1)
            let u = -natural / cfg.tau, v = -(first - lead) / cfg.tau
            let m = max(u, v)
            wake = -cfg.tau * (m + log(exp(u - m) + exp(v - m)))
        }
        // time asleep = efficiency x (wake - onset); efficiency starts from the stage-1 ratio
        let eff0 = min(max(a[0] / max(a[2] - a[1], 1), 0.5), 0.99)
        let eff = 1 / (1 + exp(-(log(eff0 / (1 - eff0)) + o[5])))
        let asleep = eff * max(wake - onset, 0.5)
        let med = [asleep, onset, wake, a[3] + o[3]]
        return (0..<4).map { j in
            let lo = softplus(o[6 + 2 * j] + 1) * cfg.scale[j]
            let hi = softplus(o[7 + 2 * j] + 1) * cfg.scale[j]
            return [med[j] - lo, med[j], med[j] + hi]
        }
    }
}
