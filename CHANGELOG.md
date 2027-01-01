# Changelog

## [Unreleased]

### Fixed

- Compute `premultiply_alpha_*_u8` in `u16` instead of `u32` (exact with max
  intermediate `65_407 <= u16::MAX`), halving vector lane width and avoiding the
  LLVM <= 23.x big-endian AArch64 `tryCombineMULLWithUZP1` auto-vectorization
  miscompile so all 168 `garb::bytes` operations pass on `aarch64_be`.

## [0.3.1] - 2027-01-01

### Added

- AVX2 and Wasm128 SIMD kernels for `gray_to_rgb`, `gray_alpha_to_rgb`,
  `gray_to_gray_alpha`, and `gray_alpha_to_gray` (including `bgr` aliases and
  strided variants).
- Table-driven permutation test coverage for all 168 default-build
  `garb::bytes` functions (contiguous and strided) with high-contrast channel
  inputs, misaligned slices, padded strides, and destination canary guards.

### Changed

- Shared SIMD row kernels across swizzle, alpha-fill, 3↔4 expand/strip,
  gray→4bpp, and weighted luma variants, and outlined x86-64 non-AVX2 scalar
  fallbacks with compile-time channel positions. Reduces code size across
  x86-64, AArch64, and Wasm128 builds while preserving SSE2 autovectorization
  on non-AVX2 x86-64 CPUs.
- Accelerated 3bpp→4bpp expansion on AVX2 (`shuf24` + overlapping SIMD tails)
  and Wasm128 (48B→64B unrolled blocks with overlapping 16px tails and a
  4-pixel fast path for short rows), 4bpp→3bpp stripping on AVX2 (128B→96B
  direct unrolling) and Wasm128 (64B→48B direct stores without stack spills),
  4bpp Wasm128 swizzles (4×16B unrolling), 4bpp weighted luma on AVX2
  (`vpmaddwd`), and `convert_u8_to_u16` / `convert_u16_to_u8` on AVX2, NEON,
  and Wasm128.

### Fixed

- Disabled little-endian NEON byte-reinterpret kernels on big-endian AArch64
  (`aarch64_be`), forwarding to the endian-neutral scalar implementations.
  (`premultiply_alpha_*_u8` can still return wrong results on `aarch64_be` due
  to an upstream LLVM autovectorizer bug.)

## [0.3.0] - 2026-12-02

### Removed

- Removed f32 pixel operations. This includes the byte depth and alpha
  converters, their aliases and strided variants, the `Rgba<f32>` alpha
  helpers in `typed_rgb` and `imgref`, and the `deinterleave` module with
  its array chunk hooks. Use `zenpixels-convert` for float pixel
  conversion. Code that still calls `garb::deinterleave` can stay on
  Garb 0.2. Zenpixels 0.5 introduces `zenpixels::plane` types for
  strided planar buffers.

### Changed

- `experimental` enables RGB565, RGBA4444, and RGBA1010102. The packed
  operations stay available under this feature and their deprecation
  notices have been removed.
- Removed the `magetypes` and `pastey` dependencies. Only the `rgb` and
  `imgref` features bring in `bytemuck` as a library dependency.

## [0.2.9] - 2026-12-01

### Deprecated

- f32 depth conversion and RGBA premultiply/unpremultiply, including strided
  byte calls and the `rgb` and `imgref` wrappers, are deprecated for removal
  in 0.3.0. Use `zenpixels-convert` for float pixel conversion.
- The `deinterleave` module, including its chunk callbacks, is deprecated
  for removal in 0.3.0. Use planar pixel APIs in `zenpixels` and
  `zenpixels-convert` when migrating.

### Added

- Gray layout conversions, BT.601/709/2020 weighted luma, u8/u16 depth
  conversion, and u8 RGBA/BGRA alpha premultiplication are available at their
  existing `garb::bytes` paths in every build. Gray and luma wrappers need
  only their corresponding `rgb` or `imgref` feature. Packed integer formats
  continue to use `experimental`.
- Versioned `examples/downstream_codegen.rs`, `benchmarks/codegen_vs_028_2026-11-21.md`, and `just asm-{v3,v4,neon,wasm128,wasm128-relaxed,all}` recipes (`cargo-show-asm` under full LTO) to audit 5-tier SIMD assembly across all downstream-exercised `garb::bytes` functions.
- WASM SIMD128 depth conversion, packed RGB-to-planar, and f32 RGBA alpha kernels.

### Fixed

- Preserve RGBA and BGRA channel order on big-endian hosts and return `PixelCountMismatch` when a packed conversion's destination size overflows (`9089c96a`).
- Gate x86 AVX2 module behind `all(target_arch = "x86_64", target_feature = "sse2")` so soft-float `x86_64-unknown-none` builds cleanly.
- Unpremultiplying f32 RGBA now returns four positive zeros wherever alpha is either signed zero, including odd tails and strided rows.

- Declare the precision-policy example's `experimental` feature requirement so no-default CI builds the library/tests without unavailable grayscale example APIs (`b6428c20`).

- RGB565/RGBA4444 compression rounds the full-range u8 value to nearest rather than dividing by 256. This corrects 15/31/7 of 256 channel values at 5/6/4-bit precision; bit-replicating expansion and exact packed round trips are preserved.

- f32 to u8/u16 widens before scaling to avoid double rounding below half-code thresholds; clamps and NaN-to-zero behavior are preserved (`70db9292`).

- `convert_u16_to_u8` rounds to nearest `(v + 128) / 257`; 127 of 65,536 inputs now increase by one (`6cd4b6d8`). Scalar, AVX2 and NEON use the same mapping.

### Changed

- Eliminate all runtime slice bounds checks and `slice_index_fail` landing pads (`32 -> 0` across all 19 downstream-exercised `garb::bytes` functions on `x86-64-v3`), unlock 4× AVX2 unrolling on cross-bpp swizzles (`rgba_to_rgb` `1.32×` faster in L2 at `77.6 GiB/s` and `1.19×` at `2 MiB`; `rgb_to_rgba` `1.57×` faster in L1 and `1.80×` faster in L2 at `135 GiB/s` via `96B->128B` `vpermd`; `gray_alpha_to_rgba` `2.01×` faster in L2 at `155 GiB/s`), cut `rgb_to_bgr` (`-93` insns) / NEON (`-48` to `-139` insns) / WASM128 (`-19` to `-111` insns) code size via `as_chunks` and bounded tails, and fuse contiguous `stride == width * bpp` strided calls into a single SIMD sweep (`4.97×` faster on contiguous `19×64` strided rows, `1.76×` faster on padded `64×64` strided rows, `-84` insns on `rgba_to_rgb_strided`).
- Upgrade `archmage` and `magetypes` to published crates.io `0.9.33` (removing git patches) and exclude repo-local metadata (`CLAUDE.md`, `AGENTS.md`, `README.md`, `apidoc/`, `.zenbench/`) from published crate archives.
- Switch float depth conversion to the same f32 reciprocal multiply and nearest-even quantization on every tier. Integer normalization stays within 1 ULP of division. Quantization can change by one code at half-code boundaries; NaN still maps to zero.


- Accept the archmage and magetypes 0.9.31 stable release.

- `convert_u8_to_f32` and `convert_u16_to_f32` are correctly rounded at every tier and position: the AVX2 and NEON bodies add one FMA correction to the reciprocal multiply, so they give the same bits as the division in tails and the scalar tier. Body values can change by 1 ULP.
- Admit archmage 0.9.31-beta.2 for crates that use `#[attune]`; 234 tests pass with `--all-features` on that version. Replace the cap with the stable floor before publishing.
- Optional packed/NEON/WASM byte loops use equivalent array chunks (`2bc509a1`); benchmark groups follow their experimental feature and active macOS CI uses ARM64 (`4ec54a01`). Default/experimental benchmark checks, strict full/minimal lint and all 222 library tests pass.
- Admit archmage 0.9.31-beta.1 while retaining the stable floor (`ec8c20eb`). Byte conversion loops use equivalent array-chunk iterators; formatting, strict library lint and default library tests pass (`523f287c`).

- `bytemuck` 1.25.0 → 1.25.2 and `imgref` 1.12.0 → 1.12.3, plus a full transitive
  lockfile refresh. **Verified byte-identical:** every one of garb's 44 two-buffer
  converters and 18 in-place converters was driven over a 54-point pixel-count grid
  straddling 4/8/16/32/64-lane block boundaries and their tails — 3,286 cases,
  4,357,308 bytes of output, SHA-256
  `8174b2c272c57c29fc4548b868a6b8188fd9ed5efd01d51577005999c0d305d7` on the old
  dependency set (bytemuck 1.25.0 / imgref 1.12.0 / archmage 0.9.21) and on the new
  one (bytemuck 1.25.2 / imgref 1.12.3 / archmage 0.9.21). The same hash also holds
  at archmage 0.9.28. Test suite unchanged at 3 suites / 232 passed / 0 failed.
- `archmage` 0.9.21, `archmage-macros` 0.9.21 and `zenbench` 0.1.7 were pinned back
  in `Cargo.lock` after the refresh moved them to 0.9.28/0.9.28/0.1.9 — zen-family
  crates do not move as a side effect of a third-party update.

### Added

- ARM NEON kernels for the experimental depth-conversion and premultiply ops,
  which previously had no NEON path and ran scalar on every aarch64 target
  (Apple Silicon, Graviton, Snapdragon). Measured on Apple M4 Pro at 1920x1080,
  NEON vs the same entry point with SIMD disabled: `convert_u8_to_f32` 1.28x,
  `convert_f32_to_u8` 1.49x, `premultiply_alpha_f32` 1.31x,
  `unpremultiply_alpha_f32` 1.14x. Covers `convert_{u8,u16,f32}` in all six
  directions plus premul/unpremul (in-place and copy), contiguous and strided.
  Full record: `benchmarks/neon_depth_premul_2026-07-28.{log,meta}`
- `bench_crossbpp_sweep` in `benches/swizzle.rs`: SIMD-vs-scalar A/B for the
  cross-bpp swizzles across 64x64 / 256x256 / 1024x1024 / 4096x4096. The suite
  previously measured only 1920x1080, which is the memory-bandwidth-bound end
  where every implementation converges and no kernel can be told apart
- `permutation_quantize_edge_values` test: verifies f32→u8/u16 quantization for
  negatives, values above 1.0, ±0.0, ±inf and NaN at every SIMD tier. The
  existing depth tests are u8→f32→u8 roundtrips and never fed out-of-range or
  non-finite input, which is exactly where a SIMD clamp can diverge from
  `f32::clamp` plus a saturating `as` cast
- Versioned public-API surface snapshot at `docs/public-api/garb.txt`,
  regenerated on every `cargo test` run via `tests/public_api_doc.rs`
  (`ZEN_API_DOC=check` verifies in CI, `=off` skips); `justfile` added with
  `api-doc` / `api-doc-check` recipes

### Fixed

- `benches/deinterleave.rs` did not compile on aarch64: the dispatch-cadence
  group named `X64V3Token` unconditionally while importing it only under
  `cfg(target_arch = "x86_64")`. The group is now arch-generic (AVX2 on x86_64,
  NEON on aarch64), so it runs on ARM for the first time

### Changed

- Exclude `.github/`, `.gitignore`, `benchmarks/`, and `tests/` from published crate package; also exclude `docs/` and `justfile`
- README overhaul: normalized the badge row, added a Quick start, fixed the `no_std` claim (only `imgref` pulls in `alloc`), refreshed the crosslink footer, and split a badge-free crates.io README (`README.crates.md`, now the `readme` target) from the GitHub `README.md`; added `benchmarks/README.md` with repro/methodology

### Resolved historical issue

- The scalar/SIMD normalization discrepancy recorded in July is fixed by
  corrected reciprocal multiplication (`ea1d5545`). Exhaustive u8/u16 input
  and row/tier checks match rounded division. The earlier 126/256 u8 count
  described that older implementation, not the 0.2.8 release comparison;
  the released 0.2.8 comparison changes 126/256 u8 values and 512/65536 u16
  values in full vector bodies. See docs/precision.md.

### QUEUED BREAKING CHANGES

<!-- Breaking changes that will ship together in the next major (or minor for 0.x) release.
     Add items here as you discover them. Do NOT ship these piecemeal — batch them. -->

## [0.2.8] - 2026-05-07

v0.2.7 is yanked. Migration is one renamed function call (see below).

### Removed (BREAKING, experimental)

- `garb::deinterleave::rgb24_chunk8_to_planes_v3(_t: X64V3Token, ...)`
- `garb::deinterleave::rgb48_chunk8_to_planes_v3(_t: X64V3Token, ...)`

These were the only two public APIs in the crate that mentioned an
archmage `Token` type in their signature. v0.2.7 shipped them by
oversight; coupling garb's semver to archmage's via a public type wasn't
intentional. Both are replaced 1:1 by tokenless equivalents below.

### Added (experimental)

- `rgb24_chunk8_to_planes_tokenless_v3` — replaces the removed `_v3`
  form. Same SIMD body (`vpshufb` deinterleave + 256-bit
  `_mm256_cvtepu8_epi32` + `_mm256_storeu_ps`); decorated with
  archmage's tier-based `#[rite(v3)]` so it's safe to call from any
  matching `#[arcane]` / `#[rite]` / `#[target_feature]` region without
  a token in the signature.
- `rgb48_chunk8_to_planes_tokenless_v3` — same pattern, `u16` source.
- Twelve pure-scalar f32 chunk primitives:
  `{rgb,rgba}_f32_chunk{4,8,16}_to_planes_scalar` and the
  `planes_to_{rgb,rgba}_f32_chunk{4,8,16}_scalar` inverses. Always
  available, always safe, no archmage dependency. Inside a caller's
  `#[arcane(<tier>)]` region they autovec to 256-bit YMM (AVX2) /
  `vld3q_f32` (NEON) / SIMD128 (wasm).

### Changed (internal, no public API change)

- The four f32 slice dispatchers (`rgb_f32_to_planes_f32`,
  `rgba_f32_to_planes_f32`, `planes_f32_to_rgb_f32`,
  `planes_f32_to_rgba_f32`, all already public in v0.2.7) are now
  decorated with `#[autoversion(v3, neon, wasm128)]` instead of
  hand-rolled `incant!` over per-arch `#[arcane]` wrappers. Identical
  asm, same behavior — replaces ~240 lines of dispatcher boilerplate.

### Migration

```rust
// Before (v0.2.7):
let (r, g, b) = garb::deinterleave::rgb24_chunk8_to_planes_v3(token, chunk);

// After (v0.2.8):
let (r, g, b) = garb::deinterleave::rgb24_chunk8_to_planes_tokenless_v3(chunk);
```

The `token` (an `archmage::X64V3Token`) must already be in scope —
caller is inside an `#[arcane]` or `#[rite]` region — but garb no
longer asks for it.

### Notes

- All new items remain gated by the existing `experimental` cargo
  feature.
- No archmage types appear in any public signature in this crate after
  v0.2.8. archmage stays a build-time dep but is not part of garb's API
  contract.

Tracking: imazen/garb#7

## [0.2.7] - 2026-04-29

### Added (experimental)

- **`deinterleave` module** under `experimental` — pure identity (no
  transfer-function, no color matrix) interleave/deinterleave between
  packed and planar pixel layouts.
  - `rgb24_to_planes_f32(&[u8], &mut [f32]; 3)` — packed RGB24 → 3×f32
    planes. AVX2 path uses 6×vpshufb + 3×vpor + 3×vpmovzxbd + 3×vcvtdq2ps
    per 8-pixel chunk in place of the 21-vpinsrb scatter LLVM produces
    for the naïve loop. NEON path uses `vld3q_u8` hardware structure-load
    (16-pixel chunks). (`a4fd62d` — feat, `cbe2587` — aarch64 fix)
  - `rgb48_to_planes_f32(&[u16], &mut [f32]; 3)` — same shape for u16
    sources. `vld3q_u16` on NEON.
  - `rgb_f32_to_planes_f32` / `rgba_f32_to_planes_f32` — f32 RGB(A)
    interleaved → planes. AVX2 routing via `#[arcane]` autovec wrapper;
    explicit `permutevar8x32` not landed yet (autovec captures most of
    the available win at 1:1 memory ratio).
  - `planes_f32_to_rgb_f32` / `planes_f32_to_rgba_f32` — inverse
    (planes → interleaved). Same autovec routing.
  - `#[doc(hidden)]` benchmark handles: `scalar_only_*`,
    `autovec_avx2_rgb24/48`. The `scalar_only_*` set is `#[inline(always)]`
    so callers can hoist dispatch outside hot loops by wrapping their
    own `#[arcane]` boundary and calling these as inline scalar inner
    kernels.
- **Chunk-level primitives** (8 pixels per call) for callers already
  inside a `#[target_feature]` region:
  - `rgb24_chunk8_to_planes_v3(X64V3Token, &[u8; 24]) -> ([f32; 8]; 3)`
  - `rgb48_chunk8_to_planes_v3(X64V3Token, &[u16; 24]) -> ([f32; 8]; 3)`
  - `rgb24_chunk8_to_planes_scalar(&[u8; 24]) -> ([f32; 8]; 3)`
  - `rgb48_chunk8_to_planes_scalar(&[u16; 24]) -> ([f32; 8]; 3)`
  These are the hooks zenanalyze's `#[magetypes]`-decorated tier1 kernels
  use to replace the inline scatter without adding raw intrinsics in
  zenanalyze (which forbids `unsafe_code`). (`84894ff`)
- `benches/deinterleave.rs` (zenbench harness) sweeping 256 px → 16 MP
  across cache tiers, plus a dispatch-cadence group that quantifies
  per-call `#[arcane]` overhead at ~9 ns/call (breakeven at ~128 px).

### Bench results (7950X with AVX2)

  RGB24 → planes (hand-SIMD vs naive scalar): peak 4.9× at L3-resident
  sizes (~262K-1MP); 1.05× at 4 MP+ where DRAM write bandwidth dominates.

  RGB48 → planes: peak 4.0×; same DRAM cliff.

  f32 RGB(A) ⇄ planes: 1.4-2.1× scatter at L1/L2; gather already tight
  (autovec captures the win); flat at L3+.

  Caller benefit (zenanalyze `tier1_bench`): Variance feature 5-7%
  faster at 1-16 MP; mixed feature sets 2-4% faster (deinterleave is
  proportionally less of total tier1 work).

### Changed

- `archmage` 0.9.21 → 0.9.21 (pin unchanged; CI now hits 0.9.23 via
  range resolution). Pulls in upstream dispatch fixes.
- `Cargo.lock` refreshed for the `deinterleave` additions.
- `cargo fmt` ran on the whole tree.

### Internal

- The `deinterleave` module is gated behind `experimental` so the API
  shape can iterate without 0.2.x→0.3.0 churn while concrete callers
  (zenanalyze, zenfilters) settle on what they want centralised here.

## [0.2.6] - 2026-04-22

### Added

- **RGBA1010102 packed-format pack/unpack** under `experimental` feature
  (`bytes::rgba1010102_to_rgba16`, `bytes::rgba16_to_rgba1010102`, plus
  `_strided` variants). Layout matches DXGI `R10G10B10A2_UNORM` /
  Vulkan `A2B10G10R10_UNORM_PACK32` / WGPU `Rgb10a2Unorm` (R in low bits,
  A in MSBs). Unpacks to interleaved `u16` channels with values in
  `[0, 1023]`; 2-bit alpha is expanded by bit replication per the
  graphics-API convention. Transfer functions are not applied — chain with
  `linear-srgb` for PQ/HLG. (PR [#3](https://github.com/imazen/garb/pull/3),
  squashed as `4f3c863`)
- `#[autoversion]` wrappers on the new RGBA1010102 pack/unpack hot loops so
  they participate in archmage's runtime SIMD dispatch alongside the rest of
  the experimental surface. (`4f3c863`)
- README and `bytes::packed_1010102` module docs document the new functions,
  the graphics-API layout match, and the alpha bit-replication convention.
  (`4f3c863`)

### Changed

- **archmage** 0.9.14 → 0.9.21. Pulls in upstream dispatch/codegen fixes.
- All dependency versions written in full per workspace policy
  (no truncated `"1"` / `"0.8"` strings): `bytemuck = "1.25.0"`,
  `rgb = "0.8.53"`, `paste = "1.0.15"`, `imgref = "1.12.0"`,
  `criterion = "0.8.2"`.
- README badges switched to `?style=flat-square` and inline with the
  `# garb` header per the imazen badge convention; added the `lib.rs`
  badge so the required-five (CI / crates.io / lib.rs / docs.rs /
  license) is complete.

## [0.2.5]

### Fixed

- **Fixed alignment panics on unaligned `&[u8]` buffers.** `bytemuck::cast_slice`
  replaced with `try_cast_slice` + scalar fallback, so byte-level functions no
  longer panic when the input isn't naturally aligned (e.g. `Vec<u8>` on Windows).
  Closes [#1](https://github.com/imazen/garb/issues/1).

### Added

- README badges (crates.io, docs.rs, CI, license, MSRV).
- Alignment benchmarks comparing aligned vs unaligned buffers across SIMD tiers.

### Changed

- CI now tests on Windows x86_64, Windows aarch64, Windows i686, macOS Intel,
  macOS aarch64, Linux x86_64, Linux aarch64, and wasm32.

## 0.2.4

Archmage migration + dep bumps. No public API changes.

### Changed

- **Migrated 20 `#[autoversion]` functions from `SimdToken` to tokenless.**
  Removes all archmage deprecation warnings. These scalar fallback functions
  are called directly (not via `incant!`), so `#[autoversion]` injects the
  token internally in tokenless mode.
- **archmage** 0.9.5 → 0.9.12.
- **criterion** 0.5 → 0.8 (dev-dependency).
- Fixed `stride / 1` identity op and complex type in test code (clippy).
- Fixed `rgb565_to_rgba` doc link to private module (rustdoc).

### Notes

- 125 tests passing, clippy clean (lib + tests), docs clean.
- No public API changes. No MSRV change (1.89).

## 0.2.3

Previous release.
