// MuveraMLX — batched, GPU-friendly MUVERA FDE for corpus-scale encoding.
//
// The whole body is guarded by `#if canImport(MLX)`. The encoder is expressed
// as a handful of dense ops — segment-sum-as-matmul (`OHᵀ @ X`) — rather than
// the scalar scatter the CPU core uses, because the scatter is the one access
// pattern Apple-Silicon GPUs handle poorly.
//
// MLX needs the Metal toolchain, so build/test this through xcodebuild, not
// `swift build`. The per-repetition random matrices come from the SAME seeded
// generators as the CPU core (`FDEInternal`, `package`-visible), so a vector
// encoded here is numerically identical to the CPU encoding (verified by a
// parity test) — up to floating-point summation order.
//
// STATUS: query (sum) and document (average), including document
// empty-partition FILL, are implemented and verified for CPU↔GPU parity.

#if canImport(MLX)
import MLX
import Muvera

/// Batched MLX implementation of MUVERA Fixed Dimensional Encoding.
public enum FixedDimensionalEncodingMLX {

    /// Encode one point cloud into its FDE on the GPU, mirroring
    /// `Muvera.generateFixedDimensionalEncoding`.
    ///
    /// - Parameters:
    ///   - pointCloud: row-major `numPoints * dimension` floats.
    ///   - config: shared FDE configuration (document-side `fillEmptyPartitions`
    ///     is supported and matches the CPU encoder).
    public static func encode(
        pointCloud: [Float],
        config: FixedDimensionalEncodingConfig
    ) throws -> [Float] {
        let dim = config.dimension
        guard dim > 0, pointCloud.count % dim == 0 else {
            throw FixedDimensionalEncodingError.mismatchedPointCloudSize(
                pointCloudSize: pointCloud.count, dimension: dim)
        }
        guard config.numSimhashProjections >= 0, config.numSimhashProjections < 31 else {
            throw FixedDimensionalEncodingError.unsupportedSimhashProjections(config.numSimhashProjections)
        }
        let useIdentity = config.projectionType == .identity
        let projDim: Int
        if useIdentity {
            projDim = dim
        } else {
            guard let pd = config.projectionDimension, pd > 0 else {
                throw FixedDimensionalEncodingError.missingProjectionDimension
            }
            projDim = pd
        }

        let numPoints = pointCloud.count / dim
        let k = config.numSimhashProjections
        let partitions = 1 << k
        let isDocument = config.encodingType == .average
        let outputCount = config.numRepetitions * partitions * projDim

        guard numPoints > 0 else { return [Float](repeating: 0, count: outputCount) }

        let x = MLXArray(pointCloud, [numPoints, dim])                       // [N, dim]
        let partitionIds = MLXArray(Array(Int32(0)..<Int32(partitions)))     // [P]
        // Binary place values 2^i for the bucket id; [k] (unused when k == 0).
        let pow2 = k > 0 ? MLXArray((0..<k).map { Int32(1 << $0) }) : MLXArray(Int32(0))

        var repFDEs: [MLXArray] = []
        repFDEs.reserveCapacity(config.numRepetitions)

        for repetition in 0..<config.numRepetitions {
            let seed = UInt64(bitPattern: Int64(config.seed + repetition))

            // Bucket id per point (plain-binary SimHash, matching the CPU core).
            let buckets: MLXArray
            if k > 0 {
                let h = MLXArray(
                    FDEInternal.simHashMatrix(seed: seed, dimension: dim, numProjections: k),
                    [dim, k])
                let bits = (matmul(x, h) .> 0).asType(Int32.self)            // [N, k]
                buckets = (bits * pow2).sum(axis: 1)                         // [N]
            } else {
                buckets = MLXArray([Int32](repeating: 0, count: numPoints))  // [N]
            }

            // One-hot [N, P] without a dedicated op: bucket == clusterId.
            let oneHot = (buckets[0..., .newAxis] .== partitionIds[.newAxis, 0...]).asType(Float.self)

            // Segment sum as matmul: OHᵀ @ X → per-partition sums [P, dim].
            let sums = matmul(oneHot.transposed(), x)
            let counts = oneHot.sum(axis: 0)                                // [P]

            // Query: sum. Document: per-partition average (empty → 0, since
            // max(count, 1) keeps the divisor ≥ 1 and the numerator is 0).
            let centers = isDocument ? sums / maximum(counts, 1)[0..., .newAxis] : sums

            // Projection matrix for this repetition (nil = identity).
            let projectionMatrix: MLXArray?
            switch config.projectionType {
            case .identity:
                projectionMatrix = nil
            case .amsSketch:
                projectionMatrix = MLXArray(
                    FDEInternal.amsProjectionMatrix(seed: seed, dimension: dim, projectionDim: projDim),
                    [dim, projDim])
            case .denseRademacher:
                projectionMatrix = MLXArray(
                    FDEInternal.denseRademacherMatrix(seed: seed, dimension: dim, projectionDim: projDim),
                    [dim, projDim])
            }
            func project(_ value: MLXArray) -> MLXArray {
                guard let r = projectionMatrix else { return value }
                return matmul(value, r)
            }

            // Project the P centers (cheaper than projecting N points; exact by linearity).
            var projected = project(centers)                                // [P, projDim]

            // Document empty-partition fill: replace empty rows with the nearest
            // non-empty cluster's first point (projected). Mirrors the CPU core.
            if isDocument, config.fillEmptyPartitions, k > 0 {
                let isEmpty = counts .== 0                                  // [P] bool
                // First point index in each cluster (argMax picks the first 1).
                let firstPoint = oneHot.argMax(axis: 0)                     // [P]
                // Nearest non-empty cluster by sign-bit Hamming on the binary
                // labels; empty columns are pushed out of reach before argMin
                // (ties resolve to the lowest index, matching the CPU core).
                let hamming = MLXArray(
                    FixedDimensionalEncodingMLX.hammingMatrix(partitions),
                    [partitions, partitions])
                let masked = hamming + (isEmpty.asType(Int32.self) * Int32(1 << 20))[.newAxis, 0...]
                let nearest = masked.argMin(axis: 1)                        // [P]
                let fillPoints = firstPoint.take(nearest, axis: 0)         // [P]
                let fillProjected = project(x.take(fillPoints, axis: 0))   // [P, projDim]
                // Blend: empty rows take the fill, others keep their centroid.
                let mask = isEmpty.asType(Float.self)[0..., .newAxis]      // [P, 1]
                projected = projected * (1 - mask) + fillProjected * mask
            }

            repFDEs.append(projected.reshaped([partitions * projDim]))
        }

        let fde = concatenated(repFDEs, axis: 0)
        fde.eval()
        return fde.asArray(Float.self)
    }

    /// Hamming distance matrix between binary partition labels (row-major P×P).
    /// `partitions` is small (`2^numSimhashProjections`), so this is cheap.
    private static func hammingMatrix(_ partitions: Int) -> [Int32] {
        var matrix = [Int32](repeating: 0, count: partitions * partitions)
        for i in 0..<partitions {
            for j in 0..<partitions {
                matrix[i * partitions + j] = Int32((UInt32(i) ^ UInt32(j)).nonzeroBitCount)
            }
        }
        return matrix
    }
}
#endif
