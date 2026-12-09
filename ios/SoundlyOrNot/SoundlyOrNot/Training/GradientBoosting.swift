import Foundation

// Stage 1 on the device: gradient-boosted regression trees with an absolute-error loss.
// Same method as scikit-learn's HistGradientBoostingRegressor (inputs cut into at most 255 bins, trees grown
// leaf by leaf on the best gain, a learned direction for missing values, leaf values = median of the residuals),
// written in plain Swift. It is not bit-identical to scikit-learn (different random numbers for the feature
// subsampling).

struct BoostParams {
    var learningRate: Double
    var maxLeaves: Int
    var maxDepth: Int
    var minLeaf: Int
    var l2: Double
    var iterations: Int
    var maxFeatures: Double

    /// The settings of our model (TREES in model.py), in target order.
    static let study: [BoostParams] = [
        BoostParams(learningRate: 0.02, maxLeaves: 31, maxDepth: 3, minLeaf: 10, l2: 20, iterations: 500, maxFeatures: 1.0),
        BoostParams(learningRate: 0.05, maxLeaves: 7, maxDepth: 5, minLeaf: 80, l2: 0, iterations: 100, maxFeatures: 0.3),
        BoostParams(learningRate: 0.03, maxLeaves: 31, maxDepth: 5, minLeaf: 40, l2: 5, iterations: 1000, maxFeatures: 0.8),
        BoostParams(learningRate: 0.01, maxLeaves: 4, maxDepth: 3, minLeaf: 80, l2: 1, iterations: 1000, maxFeatures: 0.5),
    ]
}

/// Small, fast, seedable random numbers (SplitMix64).
struct SeededRandom {
    private var state: UInt64
    init(_ seed: UInt64) { state = seed &+ 0x9E3779B97F4A7C15 }

    mutating func next() -> UInt64 {
        state = state &+ 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    mutating func uniform() -> Double { Double(next() >> 11) * (1.0 / 9007199254740992.0) }
    mutating func below(_ n: Int) -> Int { Int(next() % UInt64(n)) }

    mutating func shuffle(_ a: inout [Int]) {
        guard a.count > 1 else { return }
        for i in stride(from: a.count - 1, to: 0, by: -1) { a.swapAt(i, below(i + 1)) }
    }
}

extension ModelFile.Trees {
    static var empty: ModelFile.Trees {
        ModelFile.Trees(baseline: 0, start: [], feat: [], left: [], right: [], mgl: [], leaf: [], thr: [], val: [])
    }

    var treeCount: Int { start.count }

    /// Sum of one leaf per tree; NaN marks a missing input.
    func predict(_ x: [Double]) -> Double {
        var sum = baseline
        for root in start {
            var n = root
            while leaf[n] == 0 {
                let v = x[feat[n]]
                if v.isNaN { n = mgl[n] == 1 ? left[n] : right[n] } else { n = v <= thr[n] ? left[n] : right[n] }
            }
            sum += val[n]
        }
        return sum
    }

    /// Adds the trees of `other` after this set's (the baseline stays).
    mutating func append(_ other: ModelFile.Trees) {
        let offset = feat.count
        start += other.start.map { $0 + offset }
        feat += other.feat
        left += other.left.map { $0 + offset }
        right += other.right.map { $0 + offset }
        mgl += other.mgl
        leaf += other.leaf
        thr += other.thr
        val += other.val
    }
}

enum GradientBoosting {
    private static let missingBin = 255

    /// Cut points of one input: at most 254, so that its values fall into at most 255 bins.
    private static func cutPoints(_ column: [Double]) -> [Double] {
        let v = column.filter { !$0.isNaN }.sorted()
        guard !v.isEmpty else { return [] }
        var distinct: [Double] = []
        for x in v where distinct.last != x { distinct.append(x) }
        if distinct.count <= 255 {
            return (0..<distinct.count - 1).map { (distinct[$0] + distinct[$0 + 1]) / 2 }
        }
        var cuts: [Double] = []
        for k in 1..<255 {
            let pos = Double(v.count - 1) * Double(k) / 255
            let c = (v[Int(pos.rounded(.down))] + v[Int(pos.rounded(.up))]) / 2
            if cuts.last != c { cuts.append(c) }
        }
        return cuts
    }

    private struct Split {
        var gain = 0.0
        var feature = -1
        var bin = 0
        var missingLeft = false
        var leftCount = 0
        var leftGradient = 0.0
    }

    private struct Leaf {
        var lo, hi, depth, node: Int
        var gradient: Double
        var split: Split?
    }

    /// Fits `params.iterations` trees to `y` on the given rows of `X` (rows x inputs, NaN = missing).
    /// `initial`: predictions to start from, one per fitted row (continuing an existing model); without it the
    /// trees start from the median of `y`. `tick` is called once per tree and may throw to stop the fit.
    static func fit(_ X: [[Double]], rows: [Int], y: [Double], params p: BoostParams, initial: [Double]? = nil,
                    seed: UInt64 = 0, tick: () throws -> Void = {}) rethrows -> ModelFile.Trees {
        let n = rows.count
        let featureCount = X.first?.count ?? 0
        var out = ModelFile.Trees.empty
        guard n > 0, featureCount > 0 else { return out }
        let target = rows.map { y[$0] }

        // ---- bin every input once
        var cuts = [[Double]](repeating: [], count: featureCount)
        var bins = [UInt8](repeating: 0, count: featureCount * n)
        for f in 0..<featureCount {
            let column = rows.map { X[$0][f] }
            cuts[f] = cutPoints(column)
            for i in 0..<n {
                bins[f * n + i] = column[i].isNaN ? UInt8(missingBin) : UInt8(Stat.lowerBound(cuts[f], column[i]))
            }
        }

        var raw: [Double]
        if let initial {
            raw = initial
        } else {
            out.baseline = Stat.median(target)
            raw = [Double](repeating: out.baseline, count: n)
        }
        var gradient = [Double](repeating: 0, count: n)
        var order = [Int](0..<n)
        var random = SeededRandom(seed)
        let subset = p.maxFeatures < 1 ? max(1, Int(p.maxFeatures * Double(featureCount))) : featureCount
        var features = [Int](0..<featureCount)
        var histG = [Double](repeating: 0, count: 256)
        var histN = [Int](repeating: 0, count: 256)
        var scratch = [Int](repeating: 0, count: n)

        func bestSplit(_ leaf: Leaf) -> Split? {
            let count = leaf.hi - leaf.lo
            guard leaf.depth < p.maxDepth, count >= 2 * p.minLeaf else { return nil }
            if subset < featureCount {                     // a fresh random subset of the inputs at every node
                for k in 0..<subset { features.swapAt(k, k + random.below(featureCount - k)) }
            }
            let parent = leaf.gradient * leaf.gradient / (Double(count) + p.l2)
            var best = Split()
            for k in 0..<subset {
                let f = features[k]
                let nb = cuts[f].count + 1
                for b in 0..<nb { histG[b] = 0; histN[b] = 0 }
                histG[missingBin] = 0
                histN[missingBin] = 0
                bins.withUnsafeBufferPointer { bp in
                    let column = bp.baseAddress! + f * n
                    for q in leaf.lo..<leaf.hi {
                        let i = order[q]
                        let b = Int(column[i])
                        histG[b] += gradient[i]
                        histN[b] += 1
                    }
                }
                let missN = histN[missingBin], missG = histG[missingBin]
                var gl = 0.0, nl = 0
                // missing values to the right; with missing values present, "all known values left" is a split too
                for b in 0..<(missN > 0 ? nb : nb - 1) {
                    gl += histG[b]
                    nl += histN[b]
                    for missingLeft in [false, true] {
                        if missingLeft && (missN == 0 || b == nb - 1) { continue }
                        let g = missingLeft ? gl + missG : gl
                        let c = missingLeft ? nl + missN : nl
                        let rc = count - c
                        guard c >= p.minLeaf, rc >= p.minLeaf else { continue }
                        let gr = leaf.gradient - g
                        let gain = g * g / (Double(c) + p.l2) + gr * gr / (Double(rc) + p.l2) - parent
                        if gain > best.gain + 1e-12 {
                            best = Split(gain: gain, feature: f, bin: b, missingLeft: missN > 0 ? missingLeft : c > rc,
                                         leftCount: c, leftGradient: g)
                        }
                    }
                }
            }
            return best.feature >= 0 ? best : nil
        }

        for _ in 0..<p.iterations {
            try tick()
            var total = 0.0
            for i in 0..<n {
                gradient[i] = raw[i] > target[i] ? 1 : -1
                total += gradient[i]
            }
            // tree nodes, local indices
            var feat = [0], thr = [0.0], left = [0], right = [0], mgl = [0], isLeaf = [1], value = [0.0]
            var leaves = [Leaf(lo: 0, hi: n, depth: 0, node: 0, gradient: total)]
            leaves[0].split = bestSplit(leaves[0])
            while leaves.count < p.maxLeaves {
                var pick = -1
                for (k, l) in leaves.enumerated() where l.split != nil {
                    if pick < 0 || l.split!.gain > leaves[pick].split!.gain { pick = k }
                }
                guard pick >= 0 else { break }
                let parent = leaves[pick]
                let s = parent.split!
                // partition the node's samples: left first
                var a = parent.lo, b = 0
                for q in parent.lo..<parent.hi {
                    let i = order[q]
                    let bin = Int(bins[s.feature * n + i])
                    if bin == missingBin ? s.missingLeft : bin <= s.bin {
                        order[a] = i
                        a += 1
                    } else {
                        scratch[b] = i
                        b += 1
                    }
                }
                for q in 0..<b { order[a + q] = scratch[q] }
                let l = feat.count, r = feat.count + 1
                for _ in 0..<2 { feat.append(0); thr.append(0); left.append(0); right.append(0); mgl.append(0); isLeaf.append(1); value.append(0) }
                feat[parent.node] = s.feature
                thr[parent.node] = s.bin < cuts[s.feature].count ? cuts[s.feature][s.bin] : 1e300
                left[parent.node] = l
                right[parent.node] = r
                mgl[parent.node] = s.missingLeft ? 1 : 0
                isLeaf[parent.node] = 0
                var lc = Leaf(lo: parent.lo, hi: a, depth: parent.depth + 1, node: l, gradient: s.leftGradient)
                var rc = Leaf(lo: a, hi: parent.hi, depth: parent.depth + 1, node: r, gradient: parent.gradient - s.leftGradient)
                lc.split = bestSplit(lc)
                rc.split = bestSplit(rc)
                leaves[pick] = lc
                leaves.append(rc)
            }
            // absolute-error loss: each leaf moves its nights by the median of what is still unexplained
            for leaf in leaves {
                var residual = [Double]()
                residual.reserveCapacity(leaf.hi - leaf.lo)
                for q in leaf.lo..<leaf.hi { residual.append(target[order[q]] - raw[order[q]]) }
                let v = p.learningRate * Stat.median(residual)
                value[leaf.node] = v
                for q in leaf.lo..<leaf.hi { raw[order[q]] += v }
            }
            let offset = out.feat.count
            out.start.append(offset)
            out.feat += feat
            out.thr += thr
            out.left += left.map { $0 + offset }
            out.right += right.map { $0 + offset }
            out.mgl += mgl
            out.leaf += isLeaf
            out.val += value
        }
        return out
    }
}
