# ``Muvera``

Single-vector **Fixed Dimensional Encodings** (FDE) of multi-vector embeddings,
whose dot product approximates Chamfer similarity (MUVERA, arXiv:2405.19504).

## Overview

`Muvera` turns a *point cloud* — a set of `dimension`-sized vectors, such as
DINOv3 patch features or ColBERT token embeddings — into a single fixed-length
vector, so multi-vector retrieval can run on ordinary single-vector (MIPS)
infrastructure. For a query point cloud `Q` and document point cloud `D`,
`dot(queryFDE, documentFDE)` estimates the Chamfer similarity between them.

Query and document use a matched configuration sharing the same `seed`; the
query side sums points into SimHash partitions while the document side stores
per-partition centroids. Index the resulting vectors by **dot product**, never
cosine — the FDE norm carries the point-count signal Chamfer depends on.

```swift
import Muvera

// Matched (query, document) configs tuned for DINOv3 patch features.
let (queryConfig, docConfig) = FixedDimensionalEncodingConfig.dinoV3(dimension: 1024)

// Row-major point clouds: numPatches * dimension floats.
let queryFDE = try generateFixedDimensionalEncoding(pointCloud: queryPatches, config: queryConfig)
let docFDE   = try generateFixedDimensionalEncoding(pointCloud: docPatches,   config: docConfig)
// dot(queryFDE, docFDE) ≈ Chamfer(query, doc)
```

## Topics

### Encoding point clouds

- ``generateFixedDimensionalEncoding(pointCloud:config:)``
- ``generateQueryFixedDimensionalEncoding(pointCloud:config:)``
- ``generateDocumentFixedDimensionalEncoding(pointCloud:config:)``

### Configuring the encoder

- ``FixedDimensionalEncodingConfig``
- ``FixedDimensionalEncodingConfig/dinoV3(dimension:projectionDimension:numSimhashProjections:numRepetitions:seed:)``
- ``FixedDimensionalEncodingConfig/ProjectionType``
- ``FixedDimensionalEncodingConfig/EncodingType``

### Handling errors

- ``FixedDimensionalEncodingError``
