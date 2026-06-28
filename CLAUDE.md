# swift-muvera — agent guide

MUVERA Fixed Dimensional Encoding (arXiv:2405.19504) in Swift. Two targets:
`Muvera` (pure-Swift core, no deps) and `MLXMuvera` (GPU encoder, depends on MLX).

## Building & testing

- Core (`Muvera`): `xcrun swift test` (use `xcrun` — the default toolchain may
  not match the active SDK).
- Anything touching `MLXMuvera`: **use xcodebuild**, not `swift build` — MLX
  needs the Metal toolchain:
  - `xcodebuild -scheme MLXMuvera -destination 'platform=macOS,arch=arm64' build`
  - `xcodebuild test -scheme swift-muvera-Package -destination 'platform=macOS,arch=arm64'`
- `MLXMuvera`'s GPU kernel must stay numerically identical to the `Muvera` CPU
  encoder — `MLXParityTests` enforces this. If you change either path, keep them
  in lockstep (same seeded matrices via the `package`-level `FDEInternal`).

## Documentation

`Muvera` ships DocC reference docs (`Sources/Muvera/Documentation.docc/` and
`Scripts/build_docs.sh`). **`///` comments on public/`open` symbols are
published** to https://mnmly.github.io/swift-muvera/ and into `docs/llms.txt`.

When you add or modify a `public` declaration:

- Write a `///` comment: one-sentence summary, then a paragraph only if the
  *why* is non-obvious. Don't restate the signature.
- Document parameters with `- Parameter name:` using the **internal** name when
  there's an external label (DocC warns otherwise).
- Cross-reference with double-backtick links, e.g. `` ``FixedDimensionalEncodingConfig`` ``.
  Link syntax is signature-sensitive: `foo(_:)` ≠ `foo(_:_:)`.
- File new top-level symbols under a `## Topics` group in
  `Sources/Muvera/Documentation.docc/Muvera.md` (organized by user task).

The swift-docc-plugin dependency is **gated** behind `MUVERA_BUILD_DOC` /
`SPI_GENERATE_DOCS` in `Package.swift`, so normal builds don't resolve it.
`Scripts/build_docs.sh` sets the gate var. Verify docs with:

```bash
TOOLCHAINS=com.apple.dt.toolchain.XcodeDefault EMIT_LLMS_TXT=1 Scripts/build_docs.sh
```

Both targets are rendered on CI (macos-15, stable Xcode). Building `MLXMuvera`
docs *locally* may fail on an Xcode **beta** toolchain (a Metal-compiler bug
compiling MLX under SwiftPM); the core `Muvera` docs always build, so the local
default is `TARGETS=Muvera`.
