import XCTest

@testable import Muvera

final class FixedDimensionalEncodingTests: XCTestCase {

    // MARK: Helpers

    /// Deterministic random point cloud: `numPoints × dimension`, entries in
    /// roughly `[-1, 1]`, seeded for reproducible tests.
    private func randomPointCloud(numPoints: Int, dimension: Int, seed: UInt64) -> [Float] {
        var gen = SeededGenerator(seed: seed)
        return (0..<(numPoints * dimension)).map { _ in gen.nextUnitFloat() * 2 - 1 }
    }

    /// Deterministic random point cloud with each point L2-normalized — the
    /// regime FDE targets (e.g. normalized ColBERT token embeddings).
    private func randomUnitPointCloud(numPoints: Int, dimension: Int, seed: UInt64) -> [Float] {
        var cloud = randomPointCloud(numPoints: numPoints, dimension: dimension, seed: seed)
        for p in 0..<numPoints {
            let base = p * dimension
            var norm: Float = 0
            for k in 0..<dimension { norm += cloud[base + k] * cloud[base + k] }
            norm = max(norm.squareRoot(), 1e-6)
            for k in 0..<dimension { cloud[base + k] /= norm }
        }
        return cloud
    }

    private func dot(_ a: [Float], _ b: [Float]) -> Float {
        precondition(a.count == b.count)
        var s: Float = 0
        for i in a.indices { s += a[i] * b[i] }
        return s
    }

    /// Asymmetric Chamfer similarity from query Q to document D:
    /// `Σ_q max_d <q, d>`.
    private func chamfer(query: [Float], document: [Float], dimension: Int) -> Float {
        let qn = query.count / dimension
        let dn = document.count / dimension
        var total: Float = 0
        for i in 0..<qn {
            let q = Array(query[(i * dimension)..<((i + 1) * dimension)])
            var best = -Float.greatestFiniteMagnitude
            for j in 0..<dn {
                let d = Array(document[(j * dimension)..<((j + 1) * dimension)])
                best = max(best, dot(q, d))
            }
            total += best
        }
        return total
    }

    private func pearson(_ xs: [Float], _ ys: [Float]) -> Float {
        let n = Float(xs.count)
        let mx = xs.reduce(0, +) / n
        let my = ys.reduce(0, +) / n
        var cov: Float = 0, vx: Float = 0, vy: Float = 0
        for i in xs.indices {
            let dx = xs[i] - mx, dy = ys[i] - my
            cov += dx * dy; vx += dx * dx; vy += dy * dy
        }
        return cov / (vx.squareRoot() * vy.squareRoot())
    }

    // MARK: Output shape

    func testOutputDimensionIdentity() throws {
        let config = FixedDimensionalEncodingConfig(
            dimension: 8, numRepetitions: 3, numSimhashProjections: 4)
        let cloud = randomPointCloud(numPoints: 10, dimension: 8, seed: 1)
        let fde = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        // numRepetitions * 2^numSimhash * dimension
        XCTAssertEqual(fde.count, 3 * 16 * 8)
    }

    func testOutputDimensionAMS() throws {
        let config = FixedDimensionalEncodingConfig(
            dimension: 8, numRepetitions: 2, numSimhashProjections: 3,
            projectionType: .amsSketch, projectionDimension: 5)
        let cloud = randomPointCloud(numPoints: 10, dimension: 8, seed: 2)
        let fde = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        // numRepetitions * 2^numSimhash * projectionDimension
        XCTAssertEqual(fde.count, 2 * 8 * 5)
    }

    func testFinalProjectionDimension() throws {
        let config = FixedDimensionalEncodingConfig(
            dimension: 8, numRepetitions: 3, numSimhashProjections: 4,
            finalProjectionDimension: 64)
        let cloud = randomPointCloud(numPoints: 10, dimension: 8, seed: 3)
        let fde = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        XCTAssertEqual(fde.count, 64)
    }

    // MARK: Determinism

    func testDeterminism() throws {
        let config = FixedDimensionalEncodingConfig(
            dimension: 16, numRepetitions: 4, numSimhashProjections: 3,
            projectionType: .amsSketch, projectionDimension: 8)
        let cloud = randomPointCloud(numPoints: 12, dimension: 16, seed: 7)
        let a = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        let b = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        XCTAssertEqual(a, b)
    }

    // MARK: Exactly-checkable degenerate case (k_sim = 0, identity)

    /// With a single partition and identity projection, the query FDE is the
    /// sum of points and the document FDE is their mean, so the FDE dot product
    /// equals `Σ_q <q, mean_d d>` exactly.
    func testSinglePartitionExactDotProduct() throws {
        let dimension = 12
        let query = randomPointCloud(numPoints: 7, dimension: dimension, seed: 11)
        let document = randomPointCloud(numPoints: 9, dimension: dimension, seed: 12)

        let queryConfig = FixedDimensionalEncodingConfig(
            dimension: dimension, numSimhashProjections: 0, encodingType: .sum)
        let docConfig = FixedDimensionalEncodingConfig(
            dimension: dimension, numSimhashProjections: 0, encodingType: .average)

        let qFDE = try generateFixedDimensionalEncoding(pointCloud: query, config: queryConfig)
        let dFDE = try generateFixedDimensionalEncoding(pointCloud: document, config: docConfig)
        XCTAssertEqual(qFDE.count, dimension)
        XCTAssertEqual(dFDE.count, dimension)

        // Expected: <Σ_q q, mean_d d>.
        var sumQ = [Float](repeating: 0, count: dimension)
        for i in 0..<7 {
            for k in 0..<dimension { sumQ[k] += query[i * dimension + k] }
        }
        var meanD = [Float](repeating: 0, count: dimension)
        for j in 0..<9 {
            for k in 0..<dimension { meanD[k] += document[j * dimension + k] }
        }
        for k in 0..<dimension { meanD[k] /= 9 }

        let expected = dot(sumQ, meanD)
        let actual = dot(qFDE, dFDE)
        XCTAssertEqual(actual, expected, accuracy: 1e-3)
    }

    // MARK: Chamfer approximation

    /// Correlation of the FDE dot product with true Chamfer similarity, over
    /// `numTrials` random unit point-cloud pairs, at the given config.
    private func chamferCorrelation(
        dimension: Int, numSimhash: Int, repetitions: Int, numTrials: Int,
        projectionType: FixedDimensionalEncodingConfig.ProjectionType = .identity,
        projectionDimension: Int? = nil
    ) throws -> Float {
        let queryConfig = FixedDimensionalEncodingConfig(
            dimension: dimension, numRepetitions: repetitions,
            numSimhashProjections: numSimhash, encodingType: .sum,
            projectionType: projectionType, projectionDimension: projectionDimension)
        // Document-side empty-partition filling is the regime the paper uses;
        // it keeps every partition block populated so query mass is never lost.
        let docConfig = FixedDimensionalEncodingConfig(
            dimension: dimension, numRepetitions: repetitions,
            numSimhashProjections: numSimhash, encodingType: .average,
            projectionType: projectionType, projectionDimension: projectionDimension,
            fillEmptyPartitions: true)

        var chamfers: [Float] = []
        var fdeDots: [Float] = []
        for trial in 0..<numTrials {
            let query = randomUnitPointCloud(
                numPoints: 16, dimension: dimension, seed: UInt64(1000 + trial))
            let document = randomUnitPointCloud(
                numPoints: 48, dimension: dimension, seed: UInt64(5000 + trial))

            let qFDE = try generateFixedDimensionalEncoding(pointCloud: query, config: queryConfig)
            let dFDE = try generateFixedDimensionalEncoding(pointCloud: document, config: docConfig)

            chamfers.append(chamfer(query: query, document: document, dimension: dimension))
            // Scale by 1/numRepetitions to recover the per-repetition estimate.
            fdeDots.append(dot(qFDE, dFDE) / Float(repetitions))
        }
        return pearson(chamfers, fdeDots)
    }

    /// MUVERA's core guarantee: the FDE dot product is an unbiased Chamfer
    /// estimator whose accuracy improves (or at least doesn't degrade) as the
    /// sketch grows richer. Identity projection, dim 16, k_sim 6. Seeded data +
    /// RNG, so the numbers are deterministic, not flaky.
    func testChamferApproximationConverges() throws {
        let coarse = try chamferCorrelation(
            dimension: 16, numSimhash: 6, repetitions: 20, numTrials: 40)
        let rich = try chamferCorrelation(
            dimension: 16, numSimhash: 6, repetitions: 150, numTrials: 40)

        XCTAssertGreaterThan(coarse, 0.45, "Coarse-config correlation unexpectedly weak: \(coarse)")
        XCTAssertGreaterThan(rich, 0.65, "Rich-config Chamfer correlation too low: \(rich)")
        XCTAssertGreaterThanOrEqual(
            rich, coarse, "More repetitions should not reduce the Chamfer estimate")
    }

    // MARK: Binary partition encoding

    /// Plain-binary SimHash labels: bit `i` set iff projection `i` is positive.
    func testBinaryPartitionIndex() {
        // [+, -, +] → b0=1, b1=0, b2=1 → 1 + 4 = 5.
        let row: [Float] = [0.7, -0.2, 1.3]
        XCTAssertEqual(FDEInternal.simHashPartitionIndex(row[0..<3]), 5)
        // All negative → 0.
        XCTAssertEqual(FDEInternal.simHashPartitionIndex([-1, -1, -1][0..<3]), 0)
        // All positive (k=4) → 1+2+4+8 = 15.
        XCTAssertEqual(FDEInternal.simHashPartitionIndex([1, 1, 1, 1][0..<4]), 15)
    }

    // MARK: Dense Rademacher projection

    func testDenseRademacherOutputDimension() throws {
        let config = FixedDimensionalEncodingConfig(
            dimension: 16, numRepetitions: 3, numSimhashProjections: 4,
            projectionType: .denseRademacher, projectionDimension: 8)
        let cloud = randomPointCloud(numPoints: 12, dimension: 16, seed: 31)
        let fde = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        XCTAssertEqual(fde.count, 3 * 16 * 8)  // reps * 2^k * projDim
    }

    /// The dense Rademacher projection preserves the Chamfer-approximation
    /// guarantee even when it halves the working dimension (32 → 16). Uses a
    /// sound regime (dim 32, k_sim 5); the projection's worth shows up most as
    /// GPU-friendliness, but it must still approximate Chamfer well.
    func testDenseRademacherChamferApproximation() throws {
        let rich = try chamferCorrelation(
            dimension: 32, numSimhash: 5, repetitions: 120, numTrials: 40,
            projectionType: .denseRademacher, projectionDimension: 16)
        XCTAssertGreaterThan(rich, 0.55, "Dense-Rademacher Chamfer correlation too low: \(rich)")
    }

    // MARK: DINOv3 presets

    func testDinoV3PresetsAsymmetry() throws {
        let (query, document) = FixedDimensionalEncodingConfig.dinoV3(dimension: 128)

        // Query: sum, no fill. Document: average, fill. Everything else shared.
        XCTAssertEqual(query.encodingType, .sum)
        XCTAssertFalse(query.fillEmptyPartitions)
        XCTAssertEqual(document.encodingType, .average)
        XCTAssertTrue(document.fillEmptyPartitions)
        XCTAssertEqual(query.seed, document.seed)
        XCTAssertEqual(query.numSimhashProjections, document.numSimhashProjections)
        XCTAssertEqual(query.projectionType, .denseRademacher)
        XCTAssertEqual(document.projectionType, .denseRademacher)

        // Both encode and produce the matching output dimension.
        let q = randomUnitPointCloud(numPoints: 20, dimension: 128, seed: 41)
        let d = randomUnitPointCloud(numPoints: 200, dimension: 128, seed: 42)
        let qFDE = try generateFixedDimensionalEncoding(pointCloud: q, config: query)
        let dFDE = try generateFixedDimensionalEncoding(pointCloud: d, config: document)
        let expected = 20 * (1 << 4) * 32  // reps * 2^k_sim * projDim
        XCTAssertEqual(qFDE.count, expected)
        XCTAssertEqual(dFDE.count, expected)
        XCTAssertEqual(qFDE.count, dFDE.count)
    }

    // MARK: Empty-partition fill

    func testFillEmptyPartitionsLeavesNoZeroBlocks() throws {
        let dimension = 8
        let projectionDim = dimension
        // Many partitions, few points → guaranteed empty partitions.
        let config = FixedDimensionalEncodingConfig(
            dimension: dimension, numRepetitions: 1, numSimhashProjections: 5,
            encodingType: .average, fillEmptyPartitions: true)
        let cloud = randomPointCloud(numPoints: 6, dimension: dimension, seed: 21)
        let fde = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)

        let numPartitions = 1 << 5
        var zeroBlocks = 0
        for p in 0..<numPartitions {
            let block = fde[(p * projectionDim)..<((p + 1) * projectionDim)]
            if block.allSatisfy({ $0 == 0 }) { zeroBlocks += 1 }
        }
        XCTAssertEqual(zeroBlocks, 0, "Empty partitions were not filled")
    }

    func testWithoutFillEmptyPartitionsHasZeroBlocks() throws {
        let dimension = 8
        let config = FixedDimensionalEncodingConfig(
            dimension: dimension, numRepetitions: 1, numSimhashProjections: 5,
            encodingType: .average, fillEmptyPartitions: false)
        let cloud = randomPointCloud(numPoints: 6, dimension: dimension, seed: 21)
        let fde = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)

        let numPartitions = 1 << 5
        var zeroBlocks = 0
        for p in 0..<numPartitions {
            let block = fde[(p * dimension)..<((p + 1) * dimension)]
            if block.allSatisfy({ $0 == 0 }) { zeroBlocks += 1 }
        }
        // 6 points into 32 partitions → most are empty and stay zero.
        XCTAssertGreaterThan(zeroBlocks, 0)
    }

    // MARK: Error handling

    func testMismatchedSizeThrows() {
        let config = FixedDimensionalEncodingConfig(dimension: 8)
        let cloud = [Float](repeating: 0, count: 20)  // 20 % 8 != 0
        XCTAssertThrowsError(try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)) {
            XCTAssertEqual($0 as? FixedDimensionalEncodingError,
                           .mismatchedPointCloudSize(pointCloudSize: 20, dimension: 8))
        }
    }

    func testTooManySimhashProjectionsThrows() {
        let config = FixedDimensionalEncodingConfig(dimension: 8, numSimhashProjections: 31)
        let cloud = randomPointCloud(numPoints: 4, dimension: 8, seed: 1)
        XCTAssertThrowsError(try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)) {
            XCTAssertEqual($0 as? FixedDimensionalEncodingError,
                           .unsupportedSimhashProjections(31))
        }
    }

    func testFillEmptyPartitionsOnQueryThrows() {
        let config = FixedDimensionalEncodingConfig(
            dimension: 8, numSimhashProjections: 3,
            encodingType: .sum, fillEmptyPartitions: true)
        let cloud = randomPointCloud(numPoints: 4, dimension: 8, seed: 1)
        XCTAssertThrowsError(try generateQueryFixedDimensionalEncoding(pointCloud: cloud, config: config)) {
            XCTAssertEqual($0 as? FixedDimensionalEncodingError, .fillEmptyPartitionsOnQuery)
        }
    }

    func testAMSWithoutProjectionDimensionThrows() {
        let config = FixedDimensionalEncodingConfig(
            dimension: 8, projectionType: .amsSketch, projectionDimension: nil)
        let cloud = randomPointCloud(numPoints: 4, dimension: 8, seed: 1)
        XCTAssertThrowsError(try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)) {
            XCTAssertEqual($0 as? FixedDimensionalEncodingError, .missingProjectionDimension)
        }
    }
}
