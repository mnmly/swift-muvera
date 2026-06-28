import Foundation

/// Deterministic, seedable PRNG (SplitMix64) used to generate the SimHash,
/// AMS-sketch and Count-Sketch random matrices.
///
/// The C++ reference uses `std::mt19937`, but because this port is
/// self-consistent (it generates *both* query and document FDEs) any
/// deterministic stream works: as long as the same seed reproduces the same
/// matrices, query/document dot products approximate Chamfer similarity. A
/// fresh generator is created per matrix, seeded identically to the C++
/// `seed + repetition`, so the two sides stay in lockstep.
struct SeededGenerator: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        // Avoid the all-zero fixed point degenerating the stream.
        self.state = seed &+ 0x9E37_79B9_7F4A_7C15
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }

    /// A uniform `Float` in `[0, 1)`.
    mutating func nextUnitFloat() -> Float {
        // Top 24 bits → exact float mantissa in [0, 1).
        Float(next() >> 40) * (1.0 / Float(1 << 24))
    }

    /// A standard normal `Float` via Box–Muller. Each call consumes two uniforms.
    mutating func nextGaussian() -> Float {
        // Keep u1 strictly positive so log() is finite.
        var u1 = nextUnitFloat()
        if u1 < Float.leastNormalMagnitude { u1 = Float.leastNormalMagnitude }
        let u2 = nextUnitFloat()
        let r = (-2.0 * Foundation.log(u1)).squareRoot()
        return r * Foundation.cos(2.0 * .pi * u2)
    }

    /// A uniform integer in `0..<upperBound` (`upperBound > 0`).
    mutating func nextIndex(upperBound: Int) -> Int {
        Int(next() % UInt64(upperBound))
    }

    /// A `±1` sign with equal probability.
    mutating func nextSign() -> Float {
        (next() & 1) == 1 ? 1.0 : -1.0
    }
}
