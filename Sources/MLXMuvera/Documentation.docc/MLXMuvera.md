# ``MLXMuvera``

Batched, GPU-accelerated Fixed Dimensional Encoding for Apple Silicon, built on
[MLX](https://github.com/ml-explore/mlx-swift).

## Overview

`MLXMuvera` is the corpus-scale companion to ``Muvera``. It re-expresses the
encoder as a handful of dense ops — segment-sum-as-matmul (`OHᵀ @ X`) — instead
of the scalar scatter the CPU core uses, because the scatter is the one access
pattern Apple-Silicon GPUs run poorly.

It pulls its per-repetition random matrices from the same seeded generators as
the CPU core, so a GPU-encoded vector is numerically identical to the CPU one
(asserted by a parity test). The public surface mirrors `Muvera`, taking the
same ``Muvera/FixedDimensionalEncodingConfig``.

Because MLX requires the Metal toolchain, build this target through
`xcodebuild`, not `swift build`:

```sh
xcodebuild -scheme MLXMuvera -destination 'platform=macOS,arch=arm64' build
```

```swift
import Muvera
import MLXMuvera

let (queryConfig, _) = FixedDimensionalEncodingConfig.dinoV3(dimension: 1024)
let queryFDE = try FixedDimensionalEncodingMLX.encode(pointCloud: queryPatches, config: queryConfig)
```

## Topics

### GPU encoding

- ``FixedDimensionalEncodingMLX``
- ``FixedDimensionalEncodingMLX/encode(pointCloud:config:)``
