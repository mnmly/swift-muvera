// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "swift-muvera",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
    ],
    products: [
        .library(name: "Muvera", targets: ["Muvera"]),
        // Batched GPU encoder (depends on MLX).
        .library(name: "MLXMuvera", targets: ["MLXMuvera"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.31.4"),
    ],
    targets: [
        // Pure-Swift core: Fixed Dimensional Encoding (MUVERA, arXiv:2405.19504).
        // No external dependencies.
        .target(
            name: "Muvera"
        ),
        // Batched MLX encoder for corpus-scale indexing (named per the mlx-swift
        // `MLX<Module>` convention). Its source is guarded by `#if canImport(MLX)`.
        // Because MLX requires the Metal toolchain, build/test this target with
        // `xcodebuild` (e.g.
        // `xcodebuild -scheme MLXMuvera -destination 'platform=macOS,arch=arm64' build`),
        // not `swift build`. The `Muvera`-only scheme still builds MLX-free.
        .target(
            name: "MLXMuvera",
            dependencies: [
                "Muvera",
                .product(name: "MLX", package: "mlx-swift"),
            ]
        ),
        .testTarget(
            name: "MuveraTests",
            dependencies: ["Muvera", "MLXMuvera"]
        ),
    ]
)

// Pull in swift-docc-plugin only when generating documentation (following the
// mlx-swift convention), so normal builds and downstream consumers don't have to
// resolve an extra dependency. `Scripts/build_docs.sh` sets MUVERA_BUILD_DOC;
// the Swift Package Index sets SPI_GENERATE_DOCS.
if Context.environment["MUVERA_BUILD_DOC"] == "1"
    || Context.environment["SPI_GENERATE_DOCS"] == "1"
{
    package.dependencies.append(
        .package(url: "https://github.com/swiftlang/swift-docc-plugin", from: "1.4.3")
    )
}
