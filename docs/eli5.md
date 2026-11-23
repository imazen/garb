# garb 0.2.9 — Plain-English Mental Model (ELI5)

`garb` does one job: **rearrange `u8` pixel channels in memory** (`RGBA↔BGRA`, `RGB↔BGR`, `ARGB↔RGBA`, expand `RGB→RGBA` with `A=255`, strip `RGBA→RGB`, expand `Gray`/`GrayAlpha→RGBA`, or force alpha to `255`), as fast as possible with SIMD (`AVX2`, `NEON`, `WASM SIMD128`, scalar fallback), `#![forbid(unsafe_code)]`, and `no_std`.

---

## 1. The 3 rules you need to know

1. **Always use `garb::bytes` and handle `Result<(), SizeError>`:**
   - Every function in `garb::bytes` takes plain `&[u8]` / `&mut [u8]` slices and returns `Result<(), garb::SizeError>`.
   - **Zero panics, zero silent truncation:** if a buffer is too short or not a multiple of bytes-per-pixel, you get `Err(SizeError)` cleanly.
   - **Error-variant mapping:** for `_strided` calls, all sizing failures — `stride < width * bpp` **or** a `src`/`dst` slice shorter than `(height - 1) * stride + width * bpp` — return `Err(SizeError::InvalidStride)`. For non-strided calls, `SizeError::NotPixelAligned` and `SizeError::PixelCountMismatch` cover alignment and length mismatches.
2. **Naming convention is completely predictable:**
   - Copy: `{src}_to_{dst}(src, dst)` (e.g. `rgb_to_bgra`, `rgba_to_rgb`, `gray_to_rgba`, `argb_to_rgba`).
   - In-place mutation: `{src}_to_{dst}_inplace(buf)` (e.g. `rgba_to_bgra_inplace`, `rgb_to_bgr_inplace`, `argb_to_rgba_inplace`).
   - Force opaque alpha: `fill_alpha_rgba(buf)` (sets byte 3 = `255` for `RGBA`/`BGRA`) or `fill_alpha_argb(buf)` (sets byte 0 = `255` for `ARGB`/`ABGR`/`XRGB`/`XBGR`).
   - Padded rows: append `_strided` to any function name.
3. **Stride rule (most common stumble!):**
   - **`width` and `height` are in PIXELS.**
   - **`stride` (`src_stride`, `dst_stride`) is in BYTES** (for `garb::bytes`).
   - Argument order is always **dimensions first, strides last**:
     - In-place: `(buf, width, height, stride)`
     - Copy: `(src, dst, width, height, src_stride, dst_stride)`
   - Padding bytes between `width * bpp` and `stride` are **never read or written**. The final row does **not** need trailing padding (minimum buffer length is `(height - 1) * stride + width * bpp` when `height > 0`, or `0` when `width == 0 || height == 0`).

---

## 2. Quick recipe: GPU-padded `RGB` → `BGRA` copy

```rust
use garb::bytes::rgb_to_bgra_strided;

let width = 17;
let height = 5;
let src_stride = 64; // >= 17 * 3 = 51 bytes
let dst_stride = 80; // >= 17 * 4 = 68 bytes

let src = vec![10u8; (height - 1) * src_stride + width * 3];
let mut dst = vec![0u8; (height - 1) * dst_stride + width * 4];

rgb_to_bgra_strided(&src, &mut dst, width, height, src_stride, dst_stride)?;
# Ok::<(), garb::SizeError>(())
```

---

## 3. What `garb` does NOT do (and what is deprecated in `0.2.9`)

- `garb` is purely **byte-level channel plumbing** — it never applies sRGB/PQ/HLG transfer curves, color matrices, or color management.
  - Need transfer curves (`sRGB` / `gamma` / `PQ` / `HLG`)? Chain with **`linear-srgb`**.
  - Need full image buffers, color spaces, float depth conversion, alpha premultiplication, or weighted grayscale? Use **`zenpixels-convert`**.
- **Deprecated features in `0.2.9` (queued for removal in `0.3.0`):**
  - `experimental` (packed 565/4444/1010102, `f32` depth/premul, weighted `*_to_gray`, `garb::deinterleave`), `rgb` (`garb::typed_rgb`), and `imgref` (`garb::imgref`) emit deprecation warnings when enabled.
  - New code should depend on `garb = "0.2.9"` with default features (`std`, or `default-features = false` for `no_std`) and call `garb::bytes::*` directly.
