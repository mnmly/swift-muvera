#if canImport(MLX)
import XCTest

@testable import Muvera
import MLXMuvera

/// Verifies the MLX GPU encoder matches the pure-Swift CPU encoder numerically.
/// Both consume the same seeded random matrices, so they should agree up to
/// floating-point summation order. (Empty-partition fill is not yet in the MLX
/// path, so documents are compared with `fillEmptyPartitions == false`.)
final class MLXParityTests: XCTestCase {

    private func randomPointCloud(numPoints: Int, dimension: Int, seed: UInt64) -> [Float] {
        var gen = SeededGenerator(seed: seed)
        return (0..<(numPoints * dimension)).map { _ in gen.nextUnitFloat() * 2 - 1 }
    }

    private func assertClose(_ a: [Float], _ b: [Float], tol: Float = 2e-3, _ label: String) {
        XCTAssertEqual(a.count, b.count, "\(label): length mismatch")
        var maxDiff: Float = 0
        for i in a.indices {
            maxDiff = max(maxDiff, abs(a[i] - b[i]) / (1 + abs(a[i])))
        }
        XCTAssertLessThan(maxDiff, tol, "\(label): max relative diff \(maxDiff) exceeds \(tol)")
    }

    func testQueryParityIdentity() throws {
        let config = FixedDimensionalEncodingConfig(
            dimension: 24, numRepetitions: 4, numSimhashProjections: 3, encodingType: .sum)
        let cloud = randomPointCloud(numPoints: 30, dimension: 24, seed: 1)
        let cpu = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        let gpu = try FixedDimensionalEncodingMLX.encode(pointCloud: cloud, config: config)
        assertClose(cpu, gpu, "query/identity")
    }

    func testQueryParityDenseRademacher() throws {
        let config = FixedDimensionalEncodingConfig(
            dimension: 32, numRepetitions: 5, numSimhashProjections: 4, encodingType: .sum,
            projectionType: .denseRademacher, projectionDimension: 16)
        let cloud = randomPointCloud(numPoints: 40, dimension: 32, seed: 2)
        let cpu = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        let gpu = try FixedDimensionalEncodingMLX.encode(pointCloud: cloud, config: config)
        assertClose(cpu, gpu, "query/dense")
    }

    func testDocumentParityNoFill() throws {
        let config = FixedDimensionalEncodingConfig(
            dimension: 24, numRepetitions: 4, numSimhashProjections: 3, encodingType: .average,
            projectionType: .amsSketch, projectionDimension: 12, fillEmptyPartitions: false)
        let cloud = randomPointCloud(numPoints: 50, dimension: 24, seed: 3)
        let cpu = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        let gpu = try FixedDimensionalEncodingMLX.encode(pointCloud: cloud, config: config)
        assertClose(cpu, gpu, "document/ams/no-fill")
    }

    func testDocumentParityWithFill() throws {
        // Many partitions, few points → guaranteed empty partitions, so the
        // fill path is exercised. dense Rademacher projection.
        let config = FixedDimensionalEncodingConfig(
            dimension: 16, numRepetitions: 3, numSimhashProjections: 5, encodingType: .average,
            projectionType: .denseRademacher, projectionDimension: 8, fillEmptyPartitions: true)
        let cloud = randomPointCloud(numPoints: 7, dimension: 16, seed: 5)
        let cpu = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        let gpu = try FixedDimensionalEncodingMLX.encode(pointCloud: cloud, config: config)
        assertClose(cpu, gpu, "document/fill")
    }

    func testDocumentParityWithFillIdentity() throws {
        let config = FixedDimensionalEncodingConfig(
            dimension: 12, numRepetitions: 2, numSimhashProjections: 5, encodingType: .average,
            fillEmptyPartitions: true)
        let cloud = randomPointCloud(numPoints: 9, dimension: 12, seed: 6)
        let cpu = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        let gpu = try FixedDimensionalEncodingMLX.encode(pointCloud: cloud, config: config)
        assertClose(cpu, gpu, "document/fill/identity")
    }

    func testSinglePartitionParity() throws {
        // k_sim = 0 → one partition; exercises the no-SimHash branch.
        let config = FixedDimensionalEncodingConfig(
            dimension: 16, numRepetitions: 2, numSimhashProjections: 0, encodingType: .average)
        let cloud = randomPointCloud(numPoints: 12, dimension: 16, seed: 4)
        let cpu = try generateFixedDimensionalEncoding(pointCloud: cloud, config: config)
        let gpu = try FixedDimensionalEncodingMLX.encode(pointCloud: cloud, config: config)
        assertClose(cpu, gpu, "single-partition")
    }
}
#endif
