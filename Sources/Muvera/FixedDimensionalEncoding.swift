import Foundation

// Fixed Dimensional Encoding (FDE) — MUVERA, arXiv:2405.19504.
//
// Converts a *point cloud* (a concatenated list of `dimension`-sized vectors,
// e.g. DINOv3 patch features or ColBERT token embeddings) into a single
// fixed-length vector such that `dot(queryFDE, documentFDE)` approximates the
// Chamfer similarity between the two original point clouds.
//
// IMPORTANT: the FDE dot product *is* the Chamfer estimate — an unnormalized
// sum. Index the resulting vectors by DOT PRODUCT (MIPS), never cosine: a point
// cloud with more points legitimately yields a larger-norm FDE, and that
// magnitude is signal, not noise.
//
// Conventions follow the consensus dialect: plain-binary SimHash partitions,
// dense-Rademacher inner projection (recommended), per-repetition `seed+rep`
// random matrices. Self-consistent rather than byte-compatible with any
// reference implementation (see `SeededGenerator`).

/// Generate an FDE, routing to query/document encoding by
/// ``FixedDimensionalEncodingConfig/encodingType``
/// (`.sum` → query, `.average` → document).
public func generateFixedDimensionalEncoding(
    pointCloud: [Float],
    config: FixedDimensionalEncodingConfig
) throws -> [Float] {
    switch config.encodingType {
    case .sum:
        return try generateQueryFixedDimensionalEncoding(pointCloud: pointCloud, config: config)
    case .average:
        return try generateDocumentFixedDimensionalEncoding(pointCloud: pointCloud, config: config)
    }
}

/// Generate a **query** FDE: points are summed into their partition's block
/// (no per-partition normalization, no empty-partition filling).
public func generateQueryFixedDimensionalEncoding(
    pointCloud: [Float],
    config: FixedDimensionalEncodingConfig
) throws -> [Float] {
    if config.fillEmptyPartitions {
        throw FixedDimensionalEncodingError.fillEmptyPartitionsOnQuery
    }
    return try encode(pointCloud: pointCloud, config: config, isDocument: false)
}

/// Generate a **document** FDE: each partition's block holds the centroid of
/// the points mapped to it, with optional empty-partition filling.
public func generateDocumentFixedDimensionalEncoding(
    pointCloud: [Float],
    config: FixedDimensionalEncodingConfig
) throws -> [Float] {
    try encode(pointCloud: pointCloud, config: config, isDocument: true)
}

// MARK: - Core

private func encode(
    pointCloud: [Float],
    config: FixedDimensionalEncodingConfig,
    isDocument: Bool
) throws -> [Float] {
    let dimension = config.dimension
    guard dimension > 0, pointCloud.count % dimension == 0 else {
        throw FixedDimensionalEncodingError.mismatchedPointCloudSize(
            pointCloudSize: pointCloud.count, dimension: dimension)
    }
    guard config.numSimhashProjections >= 0, config.numSimhashProjections < 31 else {
        throw FixedDimensionalEncodingError.unsupportedSimhashProjections(config.numSimhashProjections)
    }

    let numPoints = pointCloud.count / dimension
    let useIdentity = config.projectionType == .identity
    let projectionDim: Int
    if useIdentity {
        projectionDim = dimension
    } else {
        guard let pd = config.projectionDimension, pd > 0 else {
            throw FixedDimensionalEncodingError.missingProjectionDimension
        }
        projectionDim = pd
    }

    let numSimhash = config.numSimhashProjections
    let numPartitions = 1 << numSimhash
    let repBlock = numPartitions * projectionDim
    var out = [Float](repeating: 0, count: config.numRepetitions * repBlock)

    for repetition in 0..<config.numRepetitions {
        let matrixSeed = UInt64(bitPattern: Int64(config.seed + repetition))

        // SimHash sketch: numPoints × numSimhash (empty when numSimhash == 0).
        var sketch: [Float] = []
        if numSimhash > 0 {
            let simHash = FDEInternal.simHashMatrix(
                seed: matrixSeed, dimension: dimension, numProjections: numSimhash)
            sketch = FDEInternal.matmul(pointCloud, simHash, m: numPoints, k: dimension, n: numSimhash)
        }

        // Projected points: numPoints × projectionDim.
        let projected: [Float]
        switch config.projectionType {
        case .identity:
            projected = pointCloud
        case .amsSketch:
            let m = FDEInternal.amsProjectionMatrix(
                seed: matrixSeed, dimension: dimension, projectionDim: projectionDim)
            projected = FDEInternal.matmul(pointCloud, m, m: numPoints, k: dimension, n: projectionDim)
        case .denseRademacher:
            let m = FDEInternal.denseRademacherMatrix(
                seed: matrixSeed, dimension: dimension, projectionDim: projectionDim)
            projected = FDEInternal.matmul(pointCloud, m, m: numPoints, k: dimension, n: projectionDim)
        }

        // Scatter-add each point into its partition block, tracking the first
        // point per partition for cluster-level empty fill.
        var partitionSizes = [Float](repeating: 0, count: numPartitions)
        var firstPointInPartition = [Int](repeating: -1, count: numPartitions)
        for point in 0..<numPoints {
            let partition: Int
            if numSimhash > 0 {
                let rowStart = point * numSimhash
                partition = Int(FDEInternal.simHashPartitionIndex(
                    sketch[rowStart..<(rowStart + numSimhash)]))
            } else {
                partition = 0
            }
            if firstPointInPartition[partition] == -1 {
                firstPointInPartition[partition] = point
            }
            let base = repetition * repBlock + partition * projectionDim
            let src = point * projectionDim
            for k in 0..<projectionDim {
                out[base + k] += projected[src + k]
            }
            partitionSizes[partition] += 1
        }

        guard isDocument else { continue }

        // Document side: normalize each non-empty partition to its centroid.
        for partition in 0..<numPartitions where partitionSizes[partition] > 0 {
            let base = repetition * repBlock + partition * projectionDim
            let size = partitionSizes[partition]
            for k in 0..<projectionDim {
                out[base + k] /= size
            }
        }

        // Fill empty partitions with the nearest non-empty cluster's first
        // point (cluster-level Hamming on the binary partition labels — which
        // are the SimHash sign bits). Ties resolve to the lowest cluster index.
        if config.fillEmptyPartitions, numSimhash > 0 {
            for partition in 0..<numPartitions where partitionSizes[partition] == 0 {
                var nearest = -1
                var minDistance = Int.max
                for other in 0..<numPartitions where partitionSizes[other] > 0 {
                    let distance = (UInt32(partition) ^ UInt32(other)).nonzeroBitCount
                    if distance < minDistance {
                        minDistance = distance
                        nearest = other
                    }
                }
                guard nearest >= 0 else { continue }
                let base = repetition * repBlock + partition * projectionDim
                let src = firstPointInPartition[nearest] * projectionDim
                for k in 0..<projectionDim {
                    out[base + k] = projected[src + k]
                }
            }
        }
    }

    if let finalDim = config.finalProjectionDimension {
        let seed = UInt64(bitPattern: Int64(config.seed))
        return FDEInternal.applyCountSketch(out, finalDimension: finalDim, seed: seed)
    }
    return out
}
