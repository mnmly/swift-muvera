import Foundation

#if canImport(Accelerate)
import Accelerate
#endif

/// Internal numeric helpers: dense matrix multiply, SimHash partitioning,
/// random projection matrices and the Count-Sketch projection.
///
/// Marked `package` (not `private`) so a sibling MLX batch target can reuse the
/// exact same seeded random matrices, keeping CPU and GPU encodings consistent.
package enum FDEInternal {

    // MARK: SimHash partitioning

    /// Partition index for one projected row (length `numSimhashProjections`).
    ///
    /// Plain **binary** encoding (matching fastembed): bit `i` is set when the
    /// `i`-th projection is positive, i.e. `Σ_i [row[i] > 0] · 2^i`. This is a
    /// bijective relabeling of the buckets — query and document use the same
    /// scheme, so the FDE dot product is unaffected by the choice — but binary
    /// vectorizes to one matmul + sign and makes the cluster-level Hamming fill
    /// trivial (bucket id bits *are* the sign bits).
    package static func simHashPartitionIndex(_ row: ArraySlice<Float>) -> UInt32 {
        var partition: UInt32 = 0
        for (i, value) in row.enumerated() where value > 0 {
            partition |= (UInt32(1) << i)
        }
        return partition
    }

    // MARK: Random matrices

    /// Gaussian SimHash hyperplane matrix `dimension × numProjections`
    /// (row-major), seeded.
    package static func simHashMatrix(seed: UInt64, dimension: Int, numProjections: Int) -> [Float] {
        var gen = SeededGenerator(seed: seed)
        var matrix = [Float](repeating: 0, count: dimension * numProjections)
        for i in 0..<(dimension * numProjections) {
            matrix[i] = gen.nextGaussian()
        }
        return matrix
    }

    /// Sparse AMS / Count-Sketch projection matrix `dimension × projectionDim`
    /// (row-major), seeded. Each input row has exactly one `±1` entry. Cheap
    /// (O(dimension) nonzeros) but higher-variance than a dense projection.
    package static func amsProjectionMatrix(seed: UInt64, dimension: Int, projectionDim: Int) -> [Float] {
        var gen = SeededGenerator(seed: seed)
        var matrix = [Float](repeating: 0, count: dimension * projectionDim)
        for i in 0..<dimension {
            let col = gen.nextIndex(upperBound: projectionDim)
            matrix[i * projectionDim + col] = gen.nextSign()
        }
        return matrix
    }

    /// Dense Rademacher projection matrix `dimension × projectionDim`
    /// (row-major), seeded. Every entry is `±1 · (1/√projectionDim)` — a proper
    /// Johnson–Lindenstrauss map: unbiased, low-variance, near-isometric, and a
    /// dense GEMM that Apple-Silicon GPUs run efficiently. Preferred for
    /// high-dimensional features (e.g. DINOv3 patches).
    package static func denseRademacherMatrix(seed: UInt64, dimension: Int, projectionDim: Int) -> [Float] {
        var gen = SeededGenerator(seed: seed)
        let scale = 1.0 / Float(projectionDim).squareRoot()
        var matrix = [Float](repeating: 0, count: dimension * projectionDim)
        for i in 0..<(dimension * projectionDim) {
            matrix[i] = gen.nextSign() * scale
        }
        return matrix
    }

    // MARK: Dense matmul

    /// Row-major dense multiply: `A(m×k) · B(k×n) → C(m×n)`.
    package static func matmul(_ a: [Float], _ b: [Float], m: Int, k: Int, n: Int) -> [Float] {
        var c = [Float](repeating: 0, count: m * n)
        if m == 0 || n == 0 || k == 0 { return c }
        a.withUnsafeBufferPointer { ap in
            b.withUnsafeBufferPointer { bp in
                c.withUnsafeMutableBufferPointer { cp in
                    #if canImport(Accelerate)
                    // C(m×n) = A(m×k) · B(k×n), row-major. vDSP_mmul args are
                    // (A, strideA, B, strideB, C, strideC, M, N, P) with M=m, N=n, P=k.
                    vDSP_mmul(
                        ap.baseAddress!, 1,
                        bp.baseAddress!, 1,
                        cp.baseAddress!, 1,
                        vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
                    #else
                    // ikj loop order for sequential access to B and C rows.
                    for i in 0..<m {
                        let aRow = i * k
                        let cRow = i * n
                        for p in 0..<k {
                            let aVal = ap[aRow + p]
                            if aVal == 0 { continue }
                            let bRow = p * n
                            for j in 0..<n {
                                cp[cRow + j] += aVal * bp[bRow + j]
                            }
                        }
                    }
                    #endif
                }
            }
        }
        return c
    }

    // MARK: Count-Sketch

    /// Project `input` down to `finalDimension` via a sparse Count-Sketch
    /// (each input coordinate maps to one output coordinate with a random sign).
    package static func applyCountSketch(_ input: [Float], finalDimension: Int, seed: UInt64) -> [Float] {
        var gen = SeededGenerator(seed: seed)
        var out = [Float](repeating: 0, count: finalDimension)
        for value in input {
            let index = gen.nextIndex(upperBound: finalDimension)
            out[index] += gen.nextSign() * value
        }
        return out
    }
}
