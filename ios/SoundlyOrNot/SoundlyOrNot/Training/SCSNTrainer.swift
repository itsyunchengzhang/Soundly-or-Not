import Accelerate
import Foundation

// Stage 2b on the device: the Schedule-Constrained Sleep Network (SCSN) of model.py.
// Two hidden layers (GELU, dropout), a zero-initialized head, the soft-minimum wake rule,
// time asleep = efficiency x (wake - onset), and three quantiles per target trained with the pinball loss.
// Forward and backward passes are written out by hand.

/// What the network sees besides the standardized inputs: targets, anchors (stage-1 output) and tomorrow's first event.
struct SCSNData {
    var x: [Double]            // rows x inputs, row-major
    var y: [Double]            // rows x 4, hours / count; NaN = unknown
    var anchor: [Double]       // rows x 4, hours / count
    var first: [Double]        // hours after noon; NaN = no event
    var rows: Int
    var inputs: Int
}

struct SCSNNet {
    static let outputs = 14
    static let quantiles = [0.1, 0.5, 0.9]
    let inputs, hidden: Int
    // weights stored input-major (in x out) so that a layer is one matrix product
    var w1, b1, w2, b2, w3, b3: [Double]

    init(inputs: Int, hidden: Int, random: inout SeededRandom) {
        self.inputs = inputs
        self.hidden = hidden
        func uniform(_ count: Int, _ fanIn: Int, _ r: inout SeededRandom) -> [Double] {
            let bound = 1 / Double(fanIn).squareRoot()
            return (0..<count).map { _ in (2 * r.uniform() - 1) * bound }
        }
        w1 = uniform(inputs * hidden, inputs, &random)
        b1 = uniform(hidden, inputs, &random)
        w2 = uniform(hidden * hidden, hidden, &random)
        b2 = uniform(hidden, hidden, &random)
        w3 = [Double](repeating: 0, count: hidden * Self.outputs)     // the head starts at zero: output = anchors
        b3 = [Double](repeating: 0, count: Self.outputs)
    }

    /// As stored in the model file (out x in).
    var file: ModelFile.Net {
        func rows(_ w: [Double], _ fanIn: Int, _ fanOut: Int) -> [[Double]] {
            (0..<fanOut).map { o in (0..<fanIn).map { w[$0 * fanOut + o] } }
        }
        return ModelFile.Net(w1: rows(w1, inputs, hidden), w2: rows(w2, hidden, hidden), w3: rows(w3, hidden, Self.outputs),
                             b1: b1, b2: b2, b3: b3)
    }
}

enum SCSNTrainer {
    struct Settings {
        var hidden = 64
        var dropout = 0.2
        var learningRate = 1e-3
        var weightDecay = 1e-3
        var tau = 0.25
        var batch = 64
        var patience = 40
        var maxEpochs = 400
    }

    private static func gelu(_ v: Double) -> Double { 0.5 * v * (1 + erf(v / 2.0.squareRoot())) }
    private static func geluSlope(_ v: Double) -> Double {
        0.5 * (1 + erf(v / 2.0.squareRoot())) + v * exp(-0.5 * v * v) / (2 * Double.pi).squareRoot()
    }
    private static func softplus(_ v: Double) -> Double { v > 30 ? v : log1p(exp(v)) }
    private static func sigmoid(_ v: Double) -> Double { 1 / (1 + exp(-v)) }

    /// Loss of one night given the head outputs `o` (14 numbers); adds d loss / d o to `grad` when it is given.
    /// `count` = number of known targets in the batch (the loss is their mean).
    static func head(_ o: UnsafePointer<Double>, y: UnsafePointer<Double>, anchor a: UnsafePointer<Double>, first: Double,
                     scale: [Double], tau: Double, count: Double, grad: UnsafeMutablePointer<Double>?) -> Double {
        let onset = a[1] + o[1]
        let natural = a[2] + o[2]
        var wake = natural, dWakeNatural = 1.0, dWakeLead = 0.0
        if !first.isNaN {
            // wake = soft minimum of the natural wake time and (first event - preparation time)
            let lead = 0.25 + softplus(o[4] + 1)
            let u = -natural / tau, v = -(first - lead) / tau
            let m = max(u, v)
            let eu = exp(u - m), ev = exp(v - m)
            wake = -tau * (m + log(eu + ev))
            dWakeNatural = eu / (eu + ev)
            dWakeLead = -(1 - dWakeNatural) * sigmoid(o[4] + 1)
        }
        let eff0 = min(max(a[0] / max(a[2] - a[1], 1), 0.5), 0.99)
        let eff = sigmoid(log(eff0 / (1 - eff0)) + o[5])
        let open = wake - onset > 0.5
        let duration = open ? wake - onset : 0.5
        let mid = [eff * duration, onset, wake, a[3] + o[3]]
        var loss = 0.0
        var dMid = [0.0, 0.0, 0.0, 0.0]
        for j in 0..<4 where !y[j].isNaN {
            let slopeLow = sigmoid(o[6 + 2 * j] + 1), slopeHigh = sigmoid(o[7 + 2 * j] + 1)
            let low = softplus(o[6 + 2 * j] + 1) * scale[j], high = softplus(o[7 + 2 * j] + 1) * scale[j]
            let prediction = [mid[j] - low, mid[j], mid[j] + high]
            for k in 0..<3 {
                let q = SCSNNet.quantiles[k]
                let e = (y[j] - prediction[k]) / scale[j]
                loss += max(q * e, (q - 1) * e) / count
                guard let grad else { continue }
                let d = -(e > 0 ? q : q - 1) / scale[j] / count      // d loss / d prediction
                dMid[j] += d
                if k == 0 { grad[6 + 2 * j] += -d * scale[j] * slopeLow }
                if k == 2 { grad[7 + 2 * j] += d * scale[j] * slopeHigh }
            }
        }
        if let grad {
            let dDuration = dMid[0] * eff
            let dWake = dMid[2] + (open ? dDuration : 0)
            grad[1] += dMid[1] - (open ? dDuration : 0)
            grad[2] += dWake * dWakeNatural
            grad[3] += dMid[3]
            grad[4] += dWake * dWakeLead
            grad[5] += dMid[0] * duration * eff * (1 - eff)
        }
        return loss
    }

    private static func knownTargets(_ d: SCSNData, _ rows: [Int]) -> Double {
        var c = 0.0
        for r in rows { for j in 0..<4 where !d.y[r * 4 + j].isNaN { c += 1 } }
        return max(c, 1)
    }

    /// Mean pinball loss on the given rows, without dropout.
    static func loss(_ net: SCSNNet, _ d: SCSNData, rows: [Int], scale: [Double], tau: Double) -> Double {
        var pass = Pass(net: net, capacity: rows.count)
        pass.forward(net, d, rows, dropout: 0, random: nil)
        let count = knownTargets(d, rows)
        var total = 0.0
        pass.o.withUnsafeBufferPointer { o in
            d.y.withUnsafeBufferPointer { y in
                d.anchor.withUnsafeBufferPointer { a in
                    for (b, r) in rows.enumerated() {
                        total += head(o.baseAddress! + b * SCSNNet.outputs, y: y.baseAddress! + r * 4, anchor: a.baseAddress! + r * 4,
                                      first: d.first[r], scale: scale, tau: tau, count: count, grad: nil)
                    }
                }
            }
        }
        return total
    }

    /// Buffers of one forward / backward pass.
    struct Pass {
        var x, z1, a1, m1, z2, a2, m2, o, dO: [Double]
        let inputs, hidden: Int

        init(net: SCSNNet, capacity: Int) {
            inputs = net.inputs
            hidden = net.hidden
            x = [Double](repeating: 0, count: capacity * inputs)
            z1 = [Double](repeating: 0, count: capacity * hidden)
            a1 = z1; m1 = z1; z2 = z1; a2 = z1; m2 = z1
            o = [Double](repeating: 0, count: capacity * SCSNNet.outputs)
            dO = o
        }

        private static func layer(_ input: [Double], _ w: [Double], _ bias: [Double], _ out: inout [Double], _ rows: Int, _ fanIn: Int, _ fanOut: Int) {
            vDSP_mmulD(input, 1, w, 1, &out, 1, vDSP_Length(rows), vDSP_Length(fanOut), vDSP_Length(fanIn))
            for r in 0..<rows { for c in 0..<fanOut { out[r * fanOut + c] += bias[c] } }
        }

        mutating func forward(_ net: SCSNNet, _ d: SCSNData, _ rows: [Int], dropout: Double, random: UnsafeMutablePointer<SeededRandom>?) {
            let n = rows.count
            for (b, r) in rows.enumerated() { for c in 0..<inputs { x[b * inputs + c] = d.x[r * inputs + c] } }
            Self.layer(x, net.w1, net.b1, &z1, n, inputs, hidden)
            let keep = 1 - dropout
            for i in 0..<n * hidden {
                m1[i] = dropout > 0 ? (random!.pointee.uniform() < keep ? 1 / keep : 0) : 1
                a1[i] = SCSNTrainer.gelu(z1[i]) * m1[i]
            }
            Self.layer(a1, net.w2, net.b2, &z2, n, hidden, hidden)
            for i in 0..<n * hidden {
                m2[i] = dropout > 0 ? (random!.pointee.uniform() < keep ? 1 / keep : 0) : 1
                a2[i] = SCSNTrainer.gelu(z2[i]) * m2[i]
            }
            Self.layer(a2, net.w3, net.b3, &o, n, hidden, SCSNNet.outputs)
        }
    }

    /// Gradients of the mean loss on `rows` with respect to every weight, in the order w1 b1 w2 b2 w3 b3.
    static func gradients(_ net: SCSNNet, _ d: SCSNData, rows: [Int], scale: [Double], tau: Double, dropout: Double,
                          pass: inout Pass, random: UnsafeMutablePointer<SeededRandom>?) -> (loss: Double, grads: [[Double]]) {
        let n = rows.count, h = net.hidden, k = SCSNNet.outputs, inputs = net.inputs
        pass.forward(net, d, rows, dropout: dropout, random: random)
        let count = knownTargets(d, rows)
        var total = 0.0
        for i in 0..<n * k { pass.dO[i] = 0 }
        pass.o.withUnsafeBufferPointer { o in
            pass.dO.withUnsafeMutableBufferPointer { g in
                d.y.withUnsafeBufferPointer { y in
                    d.anchor.withUnsafeBufferPointer { a in
                        for (b, r) in rows.enumerated() {
                            total += head(o.baseAddress! + b * k, y: y.baseAddress! + r * 4, anchor: a.baseAddress! + r * 4,
                                          first: d.first[r], scale: scale, tau: tau, count: count, grad: g.baseAddress! + b * k)
                        }
                    }
                }
            }
        }
        func transpose(_ m: [Double], _ rows: Int, _ cols: Int) -> [Double] {
            var t = [Double](repeating: 0, count: rows * cols)
            vDSP_mtransD(m, 1, &t, 1, vDSP_Length(cols), vDSP_Length(rows))
            return t
        }
        func product(_ a: [Double], _ b: [Double], _ m: Int, _ nn: Int, _ p: Int) -> [Double] {
            var c = [Double](repeating: 0, count: m * nn)
            vDSP_mmulD(a, 1, b, 1, &c, 1, vDSP_Length(m), vDSP_Length(nn), vDSP_Length(p))
            return c
        }
        func columnSums(_ m: [Double], _ rows: Int, _ cols: Int) -> [Double] {
            var s = [Double](repeating: 0, count: cols)
            for r in 0..<rows { for c in 0..<cols { s[c] += m[r * cols + c] } }
            return s
        }
        let dO = Array(pass.dO[0..<n * k])
        let a2 = Array(pass.a2[0..<n * h]), a1 = Array(pass.a1[0..<n * h]), x = Array(pass.x[0..<n * inputs])
        let gw3 = product(transpose(a2, n, h), dO, h, k, n)
        let gb3 = columnSums(dO, n, k)
        var dZ2 = product(dO, transpose(net.w3, h, k), n, h, k)
        for i in 0..<n * h { dZ2[i] *= pass.m2[i] * geluSlope(pass.z2[i]) }
        let gw2 = product(transpose(a1, n, h), dZ2, h, h, n)
        let gb2 = columnSums(dZ2, n, h)
        var dZ1 = product(dZ2, transpose(net.w2, h, h), n, h, h)
        for i in 0..<n * h { dZ1[i] *= pass.m1[i] * geluSlope(pass.z1[i]) }
        let gw1 = product(transpose(x, n, inputs), dZ1, inputs, h, n)
        let gb1 = columnSums(dZ1, n, h)
        return (total, [gw1, gb1, gw2, gb2, gw3, gb3])
    }

    /// AdamW state for the six weight arrays.
    private struct Adam {
        var m: [[Double]], v: [[Double]]
        var step = 0

        init(_ net: SCSNNet) {
            m = [net.w1, net.b1, net.w2, net.b2, net.w3, net.b3].map { [Double](repeating: 0, count: $0.count) }
            v = m
        }

        mutating func update(_ net: inout SCSNNet, _ grads: [[Double]], lr: Double, decay: Double) {
            step += 1
            let c1 = 1 - pow(0.9, Double(step)), c2 = 1 - pow(0.999, Double(step))
            func apply(_ w: inout [Double], _ k: Int) {
                let g = grads[k]
                for i in w.indices {
                    m[k][i] = 0.9 * m[k][i] + 0.1 * g[i]
                    v[k][i] = 0.999 * v[k][i] + 0.001 * g[i] * g[i]
                    w[i] -= lr * decay * w[i]
                    w[i] -= lr * (m[k][i] / c1) / ((v[k][i] / c2).squareRoot() + 1e-8)
                }
            }
            apply(&net.w1, 0); apply(&net.b1, 1); apply(&net.w2, 2); apply(&net.b2, 3); apply(&net.w3, 4); apply(&net.b3, 5)
        }
    }

    /// Trains one network. With `validation` rows it stops when their loss has not improved for `patience` epochs
    /// and returns the best network and its epoch; with `epochs` it trains for exactly that long.
    static func train(_ d: SCSNData, rows: [Int], validation: [Int]?, epochs: Int?, scale: [Double], settings s: Settings,
                      seed: UInt64, tick: () throws -> Void) rethrows -> (net: SCSNNet, epochs: Int) {
        var random = SeededRandom(seed &* 7919 &+ 17)
        var net = SCSNNet(inputs: d.inputs, hidden: s.hidden, random: &random)
        var adam = Adam(net)
        var pass = Pass(net: net, capacity: s.batch)
        var order = rows
        var best = Double.infinity, bestEpoch = 0, bestNet = net, bad = 0
        let limit = epochs ?? s.maxEpochs
        for epoch in 0..<limit {
            try tick()
            random.shuffle(&order)
            var i = 0
            while i < order.count {
                let batch = Array(order[i..<min(i + s.batch, order.count)])
                let g = withUnsafeMutablePointer(to: &random) {
                    gradients(net, d, rows: batch, scale: scale, tau: s.tau, dropout: s.dropout, pass: &pass, random: $0)
                }
                adam.update(&net, g.grads, lr: s.learningRate, decay: s.weightDecay)
                i += s.batch
            }
            if epochs == nil, let validation {
                let v = loss(net, d, rows: validation, scale: scale, tau: s.tau)
                if v < best - 1e-4 {
                    best = v
                    bestEpoch = epoch + 1
                    bestNet = net
                    bad = 0
                } else {
                    bad += 1
                    if bad >= s.patience { break }
                }
            }
        }
        return epochs == nil ? (bestNet, max(bestEpoch, 1)) : (net, limit)
    }
}
