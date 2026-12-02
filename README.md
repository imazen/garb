# garb [![CI](https://img.shields.io/github/actions/workflow/status/imazen/garb/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/garb/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/garb?style=flat-square)](https://crates.io/crates/garb) [![lib.rs](https://img.shields.io/crates/v/garb?style=flat-square&label=lib.rs&color=blue)](https://lib.rs/crates/garb) [![docs.rs](https://img.shields.io/docsrs/garb?style=flat-square)](https://docs.rs/garb) [![MSRV](https://img.shields.io/badge/MSRV-1.89-blue?style=flat-square)](https://doc.rust-lang.org/cargo/reference/manifest.html#the-rust-version-field) [![license](https://img.shields.io/crates/l/garb?style=flat-square)](#license) [![codecov](https://img.shields.io/codecov/c/github/imazen/garb?style=flat-square)](https://codecov.io/gh/imazen/garb)

Garb converts byte-packed pixel layouts for image decoders, renderers, and GPU
uploads. It can reorder channels, convert integer depth, compute weighted luma,
and premultiply u8 alpha in contiguous or padded rows. It uses AVX2, NEON, or
WASM SIMD128 when available, with a scalar fallback.

## Quick start

```toml
[dependencies]
garb = "0.3.0"
```

```rust
use garb::bytes::{rgb_to_bgra, rgba_to_bgra_inplace};

let mut rgba = [255, 0, 128, 64];
rgba_to_bgra_inplace(&mut rgba)?;
assert_eq!(rgba, [128, 0, 255, 64]);

let mut bgra = [0; 4];
rgb_to_bgra(&[255, 0, 128], &mut bgra)?;
assert_eq!(bgra, [128, 0, 255, 255]);
# Ok::<(), garb::SizeError>(())
```

For padded rows, call
`rgb_to_bgra_strided(src, dst, width, height, src_stride, dst_stride)`.
Width is in pixels, height is in rows, and strides are in bytes. Each buffer
must reach the last active pixel. Garb leaves row padding intact and fills
new alpha channels with 255. These operations preserve the color space.

- [Byte conversion API](https://docs.rs/garb/latest/garb/bytes/)
- [Guide to layouts, alpha, and strides](https://github.com/imazen/garb/blob/main/docs/eli5.md)
- [Precision policies](https://github.com/imazen/garb/blob/main/docs/precision.md)
- [Benchmark results](https://github.com/imazen/garb/tree/main/benchmarks)

The integer byte API works with `default-features = false` in `no_std` builds.
Packed RGB565, RGBA4444, and RGBA1010102 use `experimental`. The `rgb` and
`imgref` features provide typed wrappers.

## Upgrading from 0.2.9

Garb 0.3 removes f32 depth and alpha operations and `garb::deinterleave`.
Use `zenpixels-convert` for float pixel conversion. Code that still calls
`garb::deinterleave` can stay on Garb 0.2. Zenpixels 0.5 introduces
`zenpixels::plane` types for strided planar buffers.

## License

Licensed under either the [Apache License, Version 2.0](https://github.com/imazen/garb/blob/main/LICENSE-APACHE)
or the [MIT license](https://github.com/imazen/garb/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.

## AI-Generated Code Notice

Developed with AI coding assistance. Review critical paths for your use case.
