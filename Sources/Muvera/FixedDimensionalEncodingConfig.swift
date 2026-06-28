import Foundation

/// Configuration for Fixed Dimensional Encoding (FDE) generation.
///
/// Mirrors `FixedDimensionalEncodingConfig` from the C++ reference
/// implementation (graph-mining `sketching/point_cloud`). The proto has been
/// replaced by a plain value type — this port is self-consistent and does not
/// aim for byte-compatibility with the C++ output, so the protobuf wire format
/// is unnecessary.
///
/// See <https://arxiv.org/pdf/2405.19504> (MUVERA).
public struct FixedDimensionalEncodingConfig: Sendable, Equatable {

    /// How embeddings are accumulated into the FDE.
    ///
    /// Query-side encodings generally use ``sum`` and document-side encodings
    /// use ``average`` (per-partition centroid).
    public enum EncodingType: Sendable, Equatable {
        /// Points are summed into their partition's block. (`DEFAULT_SUM`)
        case sum
        /// Each partition's block holds the average of the points mapped to it. (`AVERAGE`)
        case average
    }

    /// How original embeddings are projected before being added to the FDE.
    public enum ProjectionType: Sendable, Equatable {
        /// No projection — original embeddings are added directly. (`DEFAULT_IDENTITY`)
        ///
        /// Impractical for high-dimensional features: the FDE has dimension
        /// `numRepetitions · 2^numSimhashProjections · dimension`.
        case identity
        /// Sparse AMS / Count-Sketch projection to ``projectionDimension``
        /// (one ±1 per input coordinate). Cheap but higher variance.
        case amsSketch
        /// Dense Rademacher projection to ``projectionDimension`` (±1 scaled by
        /// `1/√projectionDimension`) — a low-variance Johnson–Lindenstrauss map.
        /// **Recommended** for high-dimensional features such as DINOv3 patches.
        case denseRademacher
    }

    /// Dimension of each input embedding.
    public var dimension: Int

    /// Number of independent repetitions concatenated into the final FDE.
    public var numRepetitions: Int

    /// Number of SimHash projections used to partition space per repetition.
    /// Produces `2^numSimhashProjections` partitions. Must be in `0..<31`.
    public var numSimhashProjections: Int

    /// Seed for the (self-consistent) random generation. Query and document
    /// FDEs **must** share the same seed for their dot product to approximate
    /// Chamfer similarity.
    public var seed: Int

    /// Whether points are summed or averaged into their partition.
    public var encodingType: EncodingType

    /// Projection applied to embeddings before accumulation.
    public var projectionType: ProjectionType

    /// Target dimension when ``projectionType`` is ``ProjectionType/amsSketch``.
    /// Ignored for ``ProjectionType/identity``.
    public var projectionDimension: Int?

    /// If `true`, blocks for empty partitions are filled with the input point
    /// nearest to that partition (by SimHash Hamming distance). Document-side
    /// only; rejected for query encodings.
    public var fillEmptyPartitions: Bool

    /// If set, the assembled FDE is projected down to this dimension via a
    /// Count-Sketch (sparse Johnson–Lindenstrauss) projection.
    public var finalProjectionDimension: Int?

    public init(
        dimension: Int,
        numRepetitions: Int = 1,
        numSimhashProjections: Int = 0,
        seed: Int = 1,
        encodingType: EncodingType = .sum,
        projectionType: ProjectionType = .identity,
        projectionDimension: Int? = nil,
        fillEmptyPartitions: Bool = false,
        finalProjectionDimension: Int? = nil
    ) {
        self.dimension = dimension
        self.numRepetitions = numRepetitions
        self.numSimhashProjections = numSimhashProjections
        self.seed = seed
        self.encodingType = encodingType
        self.projectionType = projectionType
        self.projectionDimension = projectionDimension
        self.fillEmptyPartitions = fillEmptyPartitions
        self.finalProjectionDimension = finalProjectionDimension
    }
}

extension FixedDimensionalEncodingConfig {
    /// Recommended starting configuration for **DINOv3 patch-feature** retrieval.
    ///
    /// Returns a matched (query, document) pair that share every partition /
    /// projection setting (and `seed`) so their FDEs are comparable, differing
    /// only in the required query/document asymmetry:
    /// - query: sum, no empty-partition filling;
    /// - document: per-partition average, empty partitions filled.
    ///
    /// Defaults reflect the consensus tuning: dense-Rademacher projection,
    /// `k_sim = 4` (kept low because small region queries — tens of patches —
    /// would otherwise leave most buckets empty), `r_reps = 20`. Output
    /// dimension is `numRepetitions · 2^numSimhashProjections · projectionDimension`.
    /// Index the resulting FDEs by **dot product**, not cosine.
    public static func dinoV3(
        dimension: Int,
        projectionDimension: Int = 32,
        numSimhashProjections: Int = 4,
        numRepetitions: Int = 20,
        seed: Int = 1
    ) -> (query: FixedDimensionalEncodingConfig, document: FixedDimensionalEncodingConfig) {
        let base = FixedDimensionalEncodingConfig(
            dimension: dimension,
            numRepetitions: numRepetitions,
            numSimhashProjections: numSimhashProjections,
            seed: seed,
            projectionType: .denseRademacher,
            projectionDimension: projectionDimension)
        var query = base
        query.encodingType = .sum
        query.fillEmptyPartitions = false
        var document = base
        document.encodingType = .average
        document.fillEmptyPartitions = true
        return (query, document)
    }
}

/// Errors thrown during FDE generation. Mirrors the `absl::Status` failure
/// modes of the C++ implementation.
public enum FixedDimensionalEncodingError: Error, Equatable, CustomStringConvertible {
    /// `pointCloud.count` is not a multiple of `config.dimension`.
    case mismatchedPointCloudSize(pointCloudSize: Int, dimension: Int)
    /// `numSimhashProjections` is outside the supported `0..<31` range.
    case unsupportedSimhashProjections(Int)
    /// `fillEmptyPartitions` was requested for a query encoding.
    case fillEmptyPartitionsOnQuery
    /// A non-identity projection was requested without a positive `projectionDimension`.
    case missingProjectionDimension

    public var description: String {
        switch self {
        case let .mismatchedPointCloudSize(size, dimension):
            return "Mismatching point cloud size (\(size)) and dimension (\(dimension))."
        case let .unsupportedSimhashProjections(n):
            return "Unsupported number of simhash projections: \(n)"
        case .fillEmptyPartitionsOnQuery:
            return "Query FDE encoding does not support fillEmptyPartitions."
        case .missingProjectionDimension:
            return "A positive projection dimension must be specified if a non-identity projection type is used."
        }
    }
}
