# swift-muvera

A pure-Swift port of **MUVERA** Fixed Dimensional Encodings (FDE) — the
single-vector sketch of a multi-vector embedding whose dot product approximates
**Chamfer similarity**.

> Dhulipala, Hadian, Jayaram, Lee, Mirrokni — *MUVERA: Multi-Vector Retrieval
> via Fixed Dimensional Encodings*, arXiv:2405.19504.

📖 [API documentation](https://mnmly.github.io/swift-muvera/)

It turns a *point cloud* — a set of `dimension`-sized vectors, e.g. **DINOv3
patch features** or ColBERT token embeddings — into one fixed-length vector, so
multi-vector retrieval can run on ordinary single-vector (MIPS) infrastructure.
The encoder follows the consensus dialect drawn from Google's
[graph-mining](https://github.com/google/graph-mining) C++ reference and
[fastembed](https://github.com/qdrant/fastembed): plain-binary SimHash
partitions, a dense-Rademacher inner projection, per-repetition random matrices.

## Usage

```swift
import Muvera

// Matched query/document configs for DINOv3 patch features (1024-D here).
let (queryConfig, docConfig) = FixedDimensionalEncodingConfig.dinoV3(dimension: 1024)

// `pointCloud` is row-major: numPatches * dimension floats (drop register tokens first).
let queryFDE = try generateFixedDimensionalEncoding(pointCloud: queryPatches, config: queryConfig)
let docFDE   = try generateFixedDimensionalEncoding(pointCloud: docPatches,   config: docConfig)

// dot(queryFDE, docFDE) ≈ Chamfer(query, doc)
```

Or configure directly:

```swift
let config = FixedDimensionalEncodingConfig(
    dimension: 1024,
    numRepetitions: 20,
    numSimhashProjections: 4,            // 2^4 = 16 partitions per repetition
    encodingType: .sum,                 // query: .sum;  document: .average
    projectionType: .denseRademacher,
    projectionDimension: 32
)
```

Query and document configs **must share the same `seed`** (and matching
`dimension` / `numRepetitions` / `numSimhashProjections` / projection settings)
so their partitions and projections line up. Output dimension is
`numRepetitions · 2^numSimhashProjections · projectionDim`.

## Things that will quietly wreck recall if you get them wrong

These matter more than any internal convention:

1. **Index by DOT PRODUCT (MIPS), never cosine.** The FDE dot product *is* the
   Chamfer estimate — an unnormalized sum. A point cloud with more points
   legitimately has a larger-norm FDE; cosine-normalizing throws that signal
   away. Configure Qdrant/usearch as **Dot**.
2. **Keep the query/document asymmetry exact.** Query = sum, no fill.
   Document = per-partition average, empty partitions filled. `⟨sum_q, avg_d⟩`
   is what approximates Chamfer; making both the same silently degrades recall.
   The `dinoV3(...)` preset bakes this in.
3. **Preprocess patches consistently, and define ground truth on the same
   patches.** L2-normalize (and consider centering — SimHash hyperplanes pass
   through the origin, so a strong mean direction imbalances the buckets) and
   drop register/artifact tokens. Whatever you choose, apply it to *both* sides
   and to your exact-Chamfer ground truth, then tune the config to the smallest
   one that hits your recall target.
4. **Match `k_sim` to the *smaller* cloud.** Small region queries (tens of
   patches) leave most buckets empty at high `k_sim` → high variance. Keep
   `k_sim` ≈ 4 and raise `numRepetitions` instead.

## Projection types

| `projectionType` | What it is | When |
|---|---|---|
| `.identity` | no projection | only if `dimension` is already small |
| `.amsSketch` | sparse Count-Sketch (one ±1 per input) | CPU, very high `dimension`, FLOP-bound |
| `.denseRademacher` | dense ±1 · `1/√dim_proj` JL map | **recommended**, especially for the GPU path |

On recall, dense and AMS are comparable and regime-dependent (verified
empirically — neither dominates). Dense's robust advantage is that it's a dense
GEMM, which the MLX/GPU path runs efficiently, whereas AMS's scatter-hashing is
exactly what GPUs handle poorly.

For output-size control, prefer **PQ on the FDE** at index time over the
`finalProjectionDimension` Count-Sketch (which adds variance just to shrink the
vector). Count-Sketch is kept available but off by default.

## Design notes

- **Self-consistent, not byte-compatible.** Uses a seeded SplitMix64
  (`SeededGenerator`); it generates *both* sides, so query/doc share a seed and
  the dot product still approximates Chamfer. Reproducing the C++ `mt19937` or
  numpy `PCG64` byte-for-byte is intentionally not attempted — validate against
  your exact f16 Chamfer ground truth, not against another library's bytes.
- **Accelerate-backed.** The inner GEMM uses BLAS (`cblas_sgemm`) where
  available, with a portable scalar fallback.
- **No protobuf.** The C++ config proto is replaced by a Swift value type.

## MLXMuvera (batch / GPU)

`Sources/MLXMuvera/` is an MLX implementation for GPU encoding. The encoder is
re-expressed as dense ops — segment-sum-as-matmul (`OHᵀ @ X`) — instead of the
scalar scatter, because that's the one pattern Apple-Silicon GPUs run poorly. It
pulls its per-repetition random matrices from the same `package`-level seeded
generators as the CPU core, so a GPU-encoded vector is numerically identical to
the CPU one (a parity test asserts this).

Status: **query (sum) and document (average) implemented and parity-tested**;
document empty-partition *fill* is the one remaining piece (documented TODO in
the source). With `fillEmptyPartitions == false` the GPU and CPU paths match
exactly.

MLX needs the Metal toolchain, so the `MLXMuvera` target and its tests must be
built through **xcodebuild**, not `swift build`:

```sh
xcodebuild -scheme MLXMuvera  -destination 'platform=macOS,arch=arm64' build
xcodebuild test -scheme swift-muvera-Package -destination 'platform=macOS,arch=arm64'
```

The `Muvera`-only core has no MLX dependency.

## Testing

The pure-Swift core builds and tests without MLX:

```sh
xcrun swift test     # use xcrun if your default toolchain ≠ active SDK
```

> Note: once the MLX dependency is resolved, prefer the `xcodebuild` commands
> above — `swift build`/`swift test` will try (and may fail) to build MLX
> without the Metal toolchain.

Tests cover output dimensions, determinism, an exactly-checkable single-partition
case, binary partition labels, the Chamfer-approximation convergence guarantee
(identity and dense projections), empty-partition filling, the DINOv3 preset
asymmetry, input validation, and **CPU↔GPU numerical parity** (under
`#if canImport(MLX)`).

## License

Apache License 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). This is a Swift
port of the [MUVERA](https://arxiv.org/abs/2405.19504) FDE algorithm, derived
from the Apache-2.0 reference implementations in Google's
[graph-mining](https://github.com/google/graph-mining) and Qdrant's
[fastembed](https://github.com/qdrant/fastembed). The optional `MLXMuvera`
target depends on [mlx-swift](https://github.com/ml-explore/mlx-swift) (MIT).
