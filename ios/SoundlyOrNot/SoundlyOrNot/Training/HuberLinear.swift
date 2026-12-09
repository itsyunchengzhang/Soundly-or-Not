import Foundation

/// Stage 2a on the device: robust (Huber) linear regression with an L2 penalty.
/// Minimizes the same objective as scikit-learn's HuberRegressor,
///     sum_i [ s + H(r_i / s) * s ] + alpha * |w|^2,   H(z) = z^2 if |z| <= eps, else 2 eps |z| - eps^2,
/// jointly over the weights w, the intercept and the scale s, by alternating a weighted ridge solve
/// (for w and the intercept) with the closed-form update of s. The objective is convex, so this converges
/// to the same solution as scikit-learn's quasi-Newton solver.
enum HuberLinear {
    struct Fit {
        var coef: [Double]
        var intercept: Double
        var scale: Double
        var iterations: Int
    }

    static func fit(_ X: [[Double]], _ y: [Double], epsilon: Double = 1.35, alpha: Double,
                    maxIterations: Int = 300, tolerance: Double = 1e-9) -> Fit {
        let n = X.count, p = X.first?.count ?? 0, m = p + 1
        guard n > 0 else { return Fit(coef: [Double](repeating: 0, count: p), intercept: 0, scale: 1, iterations: 0) }
        var beta = [Double](repeating: 0, count: m)            // weights, then the intercept
        var residual = y
        var scale = max(Stat.median(y.map { abs($0 - Stat.median(y)) }) / 0.6745, 1e-6)
        var weight = [Double](repeating: 1, count: n)
        var done = 0
        for iteration in 1...maxIterations {
            done = iteration
            for i in 0..<n { let r = abs(residual[i]); weight[i] = r <= epsilon * scale ? 1 : epsilon * scale / r }
            // normal equations of the weighted ridge problem
            var A = [Double](repeating: 0, count: m * m)
            var b = [Double](repeating: 0, count: m)
            for i in 0..<n {
                let w = weight[i], row = X[i]
                for j in 0..<p {
                    let wx = w * row[j]
                    if wx != 0 {
                        for k in j..<p { A[j * m + k] += wx * row[k] }
                        A[j * m + p] += wx
                    }
                    b[j] += wx * y[i]
                }
                A[p * m + p] += w
                b[p] += w * y[i]
            }
            for j in 0..<p { A[j * m + j] += alpha * scale }
            for j in 0..<m { for k in 0..<j { A[j * m + k] = A[k * m + j] } }
            let next = solve(A, b, m)
            var change = 0.0
            for j in 0..<m { change = max(change, abs(next[j] - beta[j])) }
            beta = next
            for i in 0..<n {
                var f = beta[p]
                let row = X[i]
                for j in 0..<p { f += beta[j] * row[j] }
                residual[i] = y[i] - f
            }
            // scale: s^2 = (sum of squared inlier residuals) / (n - eps^2 * number of outliers), a fixed point
            var s = scale
            for _ in 0..<50 {
                var inside = 0.0, outliers = 0.0
                for r in residual { if abs(r) <= epsilon * s { inside += r * r } else { outliers += 1 } }
                let denominator = Double(n) - epsilon * epsilon * outliers
                let updated = denominator > 0 && inside > 0 ? (inside / denominator).squareRoot() : s * 2
                let moved = abs(updated - s)
                s = updated
                if moved < 1e-12 * max(1, s) { break }
            }
            let scaleChange = abs(s - scale)
            scale = max(s, 1e-10)
            if change < tolerance && scaleChange < tolerance { break }
        }
        return Fit(coef: Array(beta[0..<p]), intercept: beta[p], scale: scale, iterations: done)
    }

    /// Solves A x = b for a symmetric positive-definite A (Cholesky), with a tiny ridge if it is nearly singular.
    private static func solve(_ a: [Double], _ b: [Double], _ m: Int) -> [Double] {
        var L = a
        var jitter = 0.0
        while true {
            var ok = true
            L = a
            if jitter > 0 { for j in 0..<m { L[j * m + j] += jitter } }
            outer: for j in 0..<m {
                var d = L[j * m + j]
                for k in 0..<j { d -= L[j * m + k] * L[j * m + k] }
                if d <= 1e-12 { ok = false; break outer }
                let dj = d.squareRoot()
                L[j * m + j] = dj
                for i in (j + 1)..<max(j + 1, m) {
                    var v = L[i * m + j]
                    for k in 0..<j { v -= L[i * m + k] * L[j * m + k] }
                    L[i * m + j] = v / dj
                }
            }
            if ok { break }
            jitter = jitter == 0 ? 1e-8 : jitter * 10
        }
        var x = b
        for i in 0..<m {
            var v = x[i]
            for k in 0..<i { v -= L[i * m + k] * x[k] }
            x[i] = v / L[i * m + i]
        }
        for i in stride(from: m - 1, through: 0, by: -1) {
            var v = x[i]
            for k in (i + 1)..<max(i + 1, m) { v -= L[k * m + i] * x[k] }
            x[i] = v / L[i * m + i]
        }
        return x
    }
}
