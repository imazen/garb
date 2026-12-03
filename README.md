# <img src="https://raw.githubusercontent.com/imazen/garb/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> garb

<!-- crates.io:skip-start -->
[![CI](https://img.shields.io/github/actions/workflow/status/imazen/garb/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/garb/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/garb?style=flat-square)](https://crates.io/crates/garb)
[![docs.rs](https://img.shields.io/docsrs/garb/latest?style=flat-square)](https://docs.rs/garb/latest/garb/)
[![deps.rs](https://deps.rs/crate/garb/latest/status.svg?style=flat-square)](https://deps.rs/crate/garb)
[![MSRV](https://img.shields.io/badge/MSRV-1.89-52525b?style=flat-square)](https://github.com/imazen/garb/blob/main/Cargo.toml)
[![crates.io downloads](https://img.shields.io/crates/d/garb?style=flat-square)](https://crates.io/crates/garb)
<!-- crates.io:skip-end -->

<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/garb-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/garb-light.svg">
    <img alt="Imazen-Supported garb spec plate" src="https://www.imazen.io/badges/garb.svg">
  </picture>
</a>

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

## License & Support
**Imazen-Supported:** Tier 1 — Core Production · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Need our dual-licensed `zen*` codecs or imaging servers in closed-source or SaaS projects? One [All Products Pack](https://www.imazen.io/pricing) commercial-permissive license covers all of them (starting at $1 for qualifying startups/OSS).

Licensed under either the [Apache License, Version 2.0](https://github.com/imazen/garb/blob/main/LICENSE-APACHE)
or the [MIT license](https://github.com/imazen/garb/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall be
dual licensed as above, without any additional terms or conditions.

## AI-Generated Code Notice

Developed with AI coding assistance. Review critical paths for your use case.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · **garb** · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
