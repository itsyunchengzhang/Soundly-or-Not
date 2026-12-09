import Foundation

// Trains the whole forecast chain on the device, with the same recipe as model.py:
//   stage 1   boosted trees per target
//   stage 2a  Huber linear correction        } both trained on out-of-fold stage-1 predictions
//   stage 2b  SCSN network, three seeds      } (10 contiguous blocks of the training nights)
//   forecast  = stage 1 + 0.5 * linear + 0.5 * (SCSN - stage 1)
// The result is a `ModelFile`, the same format as the built-in model, so `ForecastEngine` runs it unchanged.

/// Lets the screen follow a training run and stop it. Safe to use from any thread.
final class TrainControl: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var done = 0.0
    private var total = 1.0
    private var label = ""
    private var base = 0.0, span = 1.0

    func cancel() { lock.withLock { cancelled = true } }
    var isCancelled: Bool { lock.withLock { cancelled } }

    /// (fraction of the whole run, what is happening now)
    var snapshot: (Double, String) { lock.withLock { (base + span * min(done / total, 1), label) } }

    /// Starts a stage that covers `span` of the whole run and consists of `units` steps.
    func begin(_ label: String, units: Double, from base: Double, span: Double) {
        lock.withLock {
            self.label = label
            self.base = base
            self.span = span
            done = 0
            total = max(units, 1)
        }
    }

    /// One step done; throws if the user stopped the run.
    func step(_ units: Double = 1) throws {
        try lock.withLock {
            if cancelled { throw CancellationError() }
            done += units
        }
    }
}

enum ChainTrainer {
    enum Mode: String, CaseIterable, Identifiable {
        case scratch = "From scratch"
        case continued = "Continue built-in"
        var id: String { rawValue }
    }

    struct Settings {
        var boost = BoostParams.study
        var blocks = 10
        var linearAlpha = 30.0
        var network = SCSNTrainer.Settings()
        var seeds = 3
        /// Continuing: how many trees are added to each target's built-in trees.
        var extraTreeShare = 0.2
    }

    static let minimumNights = 80
    /// Every target needs this many recorded values (e.g. awakenings need a watch that records sleep stages).
    static let minimumLabels = 20

    struct TooFewLabels: LocalizedError {
        let target: Int, count: Int
        var errorDescription: String? {
            let name = ["time asleep", "fall-asleep time", "wake-up time", "awakenings"][target]
            return "Only \(count) nights have a reliable \(name); at least \(ChainTrainer.minimumLabels) are needed to train."
        }
    }
    private static let unit: [Double] = [60, 60, 60, 1]

    /// Median imputation and standardization, fitted on the given rows (Prep in model.py).
    static func prep(_ X: [[Double]], rows: [Int]) -> ModelFile.Prep {
        let p = X.first?.count ?? 0
        var med = [Double](repeating: 0, count: p), mu = med, sd = med
        for c in 0..<p {
            let known = rows.map { X[$0][c] }.filter { !$0.isNaN }
            let m = known.isEmpty ? 0 : Stat.median(known)
            let filled = rows.map { X[$0][c].isNaN ? m : X[$0][c] }
            med[c] = m
            mu[c] = Stat.mean(filled)
            let s = Stat.std(filled)
            sd[c] = s < 1e-8 ? 1 : s
        }
        return ModelFile.Prep(med: med, mu: mu, sd: sd)
    }

    static func standardize(_ x: [Double], _ p: ModelFile.Prep) -> [Double] {
        x.indices.map { ((x[$0].isNaN ? p.med[$0] : x[$0]) - p.mu[$0]) / p.sd[$0] }
    }

    /// `n` consecutive positions cut into `k` contiguous blocks (scikit-learn's KFold without shuffling).
    static func blocks(_ n: Int, _ k: Int) -> [Range<Int>] {
        var out: [Range<Int>] = []
        var start = 0
        for b in 0..<k {
            let size = n / k + (b < n % k ? 1 : 0)
            out.append(start..<start + size)
            start += size
        }
        return out
    }

    /// Fits the chain on rows `X` (inputs, NaN = missing) and `Y` (4 targets, NaN = unknown), oldest night first.
    /// `progress` covers [from, from + span] of the control's bar. Throws `CancellationError` when stopped.
    static func fit(X: [[Double]], Y: [[Double]], features: [String], through: String, mode: Mode, builtIn: ModelFile?,
                    settings s: Settings = Settings(), control: TrainControl, from: Double = 0, span: Double = 1) throws -> ModelFile {
        let n = X.count
        let all = Array(0..<n)
        let warm = mode == .continued ? builtIn : nil
        let firstEvent = features.firstIndex(of: "cal_first_tomorrow_h") ?? 0

        // ---- stage 1: trees on all nights, plus out-of-fold predictions for stage 2
        var params = s.boost
        if warm != nil { for j in 0..<4 { params[j].iterations = max(20, Int(Double(params[j].iterations) * s.extraTreeShare)) } }
        struct Job { let target: Int; let block: Int }       // block -1 = all nights
        var jobs: [Job] = []
        var known: [[Int]] = []
        var folds: [[Range<Int>]] = []
        for j in 0..<4 {
            known.append(all.filter { !Y[$0][j].isNaN })
            if known[j].count < minimumLabels { throw TooFewLabels(target: j, count: known[j].count) }
            folds.append(blocks(known[j].count, s.blocks))
            jobs.append(Job(target: j, block: -1))
            for b in 0..<s.blocks { jobs.append(Job(target: j, block: b)) }
        }
        control.begin("Growing trees", units: Double(jobs.reduce(0) { $0 + params[$1.target].iterations }), from: from, span: span * 0.6)
        var G = [[Double]](repeating: [Double](repeating: 0, count: 4), count: n)
        var trees = [ModelFile.Trees](repeating: .empty, count: 4)
        let lock = NSLock()
        var failure: Error?
        DispatchQueue.concurrentPerform(iterations: jobs.count) { index in
            let job = jobs[index]
            let j = job.target
            if lock.withLock({ failure != nil }) { return }
            do {
                let y = Y.map { $0[j] }
                let fitRows: [Int], predictRows: [Int]
                if job.block < 0 {
                    fitRows = known[j]
                    predictRows = all
                } else {
                    let hold = folds[j][job.block]
                    fitRows = known[j].indices.filter { !hold.contains($0) }.map { known[j][$0] }
                    predictRows = hold.map { known[j][$0] }
                }
                guard !fitRows.isEmpty else { return }
                let start = warm.map { w in fitRows.map { w.gb[j].predict(X[$0]) } }
                var fitted = try GradientBoosting.fit(X, rows: fitRows, y: y, params: params[j], initial: start,
                                                      seed: UInt64(j * 1000 + job.block + 1)) { try control.step() }
                if let w = warm {                              // the new trees continue the built-in ones
                    var joined = w.gb[j]
                    joined.append(fitted)
                    fitted = joined
                }
                let predictions = predictRows.map { fitted.predict(X[$0]) }
                lock.withLock {
                    if job.block < 0 {
                        trees[j] = fitted
                        // nights without this target keep the direct prediction
                        for (k, r) in predictRows.enumerated() where Y[r][j].isNaN { G[r][j] = predictions[k] }
                    } else {
                        for (k, r) in predictRows.enumerated() { G[r][j] = predictions[k] }
                    }
                }
            } catch {
                lock.withLock { failure = error }
            }
        }
        if let failure { throw failure }

        // ---- shared preprocessing
        let P = prep(X, rows: all)
        let Z = X.map { standardize($0, P) }

        // ---- stage 2a: robust linear correction of what the trees left over
        control.begin("Fitting the linear correction", units: 4, from: from + span * 0.6, span: span * 0.05)
        var linear: [ModelFile.Linear] = []
        for j in 0..<4 {
            let g = all.map { G[$0][j] }
            let gMean = Stat.mean(g)
            var gStd = Stat.std(g)
            if gStd < 1e-12 { gStd = 1 }
            let ok = known[j]
            let scale = max(Stat.mean(ok.map { abs(Y[$0][j] - G[$0][j]) }), 1e-9)
            let design = ok.map { r in Z[r].map { min(max($0, -5), 5) } + [(G[r][j] - gMean) / gStd] }
            let fit = HuberLinear.fit(design, ok.map { (Y[$0][j] - G[$0][j]) / scale }, alpha: s.linearAlpha)
            linear.append(ModelFile.Linear(coef: fit.coef, intercept: fit.intercept, s: scale, g_mean: gMean, g_std: gStd))
            try control.step()
        }

        // ---- stage 2b: SCSN anchored on the tree output
        let scale = (0..<4).map { j in max(Stat.mean(known[j].map { abs(Y[$0][j] - G[$0][j]) }) / unit[j], 1e-6) }
        func data(_ p: ModelFile.Prep) -> SCSNData {
            var d = SCSNData(x: [], y: [], anchor: [], first: [], rows: n, inputs: features.count)
            for r in all {
                d.x += standardize(X[r], p)
                for j in 0..<4 {
                    d.y.append(Y[r][j] / unit[j])
                    d.anchor.append(G[r][j] / unit[j])
                }
                d.first.append(X[r][firstEvent] + 12)
            }
            return d
        }
        // early stopping on the most recent 15% of the nights, then a refit on all of them
        let cut = Int(Double(n) * 0.85)
        let inner = Array(0..<cut), held = Array(cut..<n)
        let innerData = data(prep(X, rows: inner)), fullData = data(P)
        let expected = Double(s.seeds) * 300
        control.begin("Training the network", units: expected, from: from + span * 0.65, span: span * 0.35)
        var nets = [SCSNNet?](repeating: nil, count: s.seeds)
        DispatchQueue.concurrentPerform(iterations: s.seeds) { seed in
            if lock.withLock({ failure != nil }) { return }
            do {
                let first = try SCSNTrainer.train(innerData, rows: inner, validation: held, epochs: nil, scale: scale,
                                                  settings: s.network, seed: UInt64(seed)) { try control.step() }
                let epochs = max(5, Int((Double(first.epochs) / 0.85).rounded()))
                let final = try SCSNTrainer.train(fullData, rows: all, validation: nil, epochs: epochs, scale: scale,
                                                  settings: s.network, seed: UInt64(seed)) { try control.step() }
                lock.withLock { nets[seed] = final.net }
            } catch {
                lock.withLock { failure = error }
            }
        }
        if let failure { throw failure }

        return ModelFile(version: 1, fitted_nights: n, fitted_through: through, features: features, first_event_feature: firstEvent,
                         prep: P, gb: trees, lin: linear,
                         scsn: ModelFile.SCSN(tau: s.network.tau, scale: scale, nets: nets.compactMap { $0?.file }),
                         trained_how: mode == .continued ? "continued" : "scratch", trained_at: .now)
    }

    /// Mean absolute error per target of `predict` on the given nights (NaN targets skipped).
    static func error(_ rows: [Int], Y: [[Double]], predict: (Int) -> [Double]) -> [Double] {
        var sum = [0.0, 0.0, 0.0, 0.0], count = [0.0, 0.0, 0.0, 0.0]
        for r in rows {
            let p = predict(r)
            for j in 0..<4 where !Y[r][j].isNaN && !p[j].isNaN {
                sum[j] += abs(p[j] - Y[r][j])
                count[j] += 1
            }
        }
        return (0..<4).map { count[$0] > 0 ? sum[$0] / count[$0] : .nan }
    }
}
