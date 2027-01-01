extern crate alloc;
extern crate std;
use super::*;
use alloc::{vec, vec::Vec};
use archmage::testing::{CompileTimePolicy, for_each_token_permutation};

fn policy() -> CompileTimePolicy {
    if std::env::var_os("CI").is_some() {
        CompileTimePolicy::Fail
    } else {
        CompileTimePolicy::WarnStderr
    }
}

// --- Helpers to generate test data ---

fn make_4bpp(n_pixels: usize) -> Vec<u8> {
    (0..n_pixels * 4)
        .map(|i| i.wrapping_mul(97).wrapping_add(31) as u8)
        .collect()
}

fn make_3bpp(n_pixels: usize) -> Vec<u8> {
    (0..n_pixels * 3)
        .map(|i| i.wrapping_mul(97).wrapping_add(31) as u8)
        .collect()
}

fn make_1bpp(n_pixels: usize) -> Vec<u8> {
    (0..n_pixels)
        .map(|i| i.wrapping_mul(97).wrapping_add(31) as u8)
        .collect()
}

fn make_2bpp(n_pixels: usize) -> Vec<u8> {
    (0..n_pixels * 2)
        .map(|i| i.wrapping_mul(97).wrapping_add(31) as u8)
        .collect()
}

// --- Reference (scalar-only) implementations for comparison ---

fn ref_swap_br(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    for px in out.as_chunks_mut::<4>().0.iter_mut() {
        px.swap(0, 2);
    }
    out
}

fn ref_copy_swap_br(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = s[3];
    }
    out
}

fn ref_fill_alpha(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    for px in out.as_chunks_mut::<4>().0.iter_mut() {
        px[3] = 255;
    }
    out
}

fn ref_rgb_to_bgra(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 3;
    let mut out = vec![0u8; n * 4];
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = 255;
    }
    out
}

fn ref_rgb_to_rgba(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 3;
    let mut out = vec![0u8; n * 4];
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
        d[3] = 255;
    }
    out
}

fn ref_gray_to_4bpp(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len() * 4];
    for (s, d) in src.iter().zip(out.as_chunks_mut::<4>().0.iter_mut()) {
        d[0] = *s;
        d[1] = *s;
        d[2] = *s;
        d[3] = 255;
    }
    out
}

fn ref_gray_alpha_to_4bpp(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 2;
    let mut out = vec![0u8; n * 4];
    for (s, d) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[0];
        d[1] = s[0];
        d[2] = s[0];
        d[3] = s[1];
    }
    out
}

// Test sizes: small (remainder only), medium (SIMD + remainder), large (multiple SIMD chunks)
const TEST_PIXEL_COUNTS: &[usize] = &[1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 100];

// -----------------------------------------------------------------------
// SIMD-dispatched operations — tested at every capability tier
// -----------------------------------------------------------------------

#[test]
fn permutation_swap_br_inplace() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let mut data = make_4bpp(n);
            let expected = ref_swap_br(&data);
            rgba_to_bgra_inplace(&mut data).unwrap();
            assert_eq!(data, expected, "swap_br_inplace n={n} tier={perm}");
        }
    });
    std::eprintln!("swap_br_inplace: {report}");
}

#[test]
fn permutation_copy_swap_br() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_4bpp(n);
            let expected = ref_copy_swap_br(&src);
            let mut dst = vec![0u8; n * 4];
            rgba_to_bgra(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "copy_swap_br n={n} tier={perm}");
        }
    });
    std::eprintln!("copy_swap_br: {report}");
}

#[test]
fn permutation_fill_alpha() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let mut data = make_4bpp(n);
            let expected = ref_fill_alpha(&data);
            fill_alpha_rgba(&mut data).unwrap();
            assert_eq!(data, expected, "fill_alpha n={n} tier={perm}");
        }
    });
    std::eprintln!("fill_alpha: {report}");
}

#[test]
fn permutation_rgb_to_bgra() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_3bpp(n);
            let expected = ref_rgb_to_bgra(&src);
            let mut dst = vec![0u8; n * 4];
            rgb_to_bgra(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "rgb_to_bgra n={n} tier={perm}");
        }
    });
    std::eprintln!("rgb_to_bgra: {report}");
}

#[test]
fn permutation_rgb_to_rgba() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_3bpp(n);
            let expected = ref_rgb_to_rgba(&src);
            let mut dst = vec![0u8; n * 4];
            rgb_to_rgba(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "rgb_to_rgba n={n} tier={perm}");
        }
    });
    std::eprintln!("rgb_to_rgba: {report}");
}

#[test]
fn permutation_gray_to_rgba() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_1bpp(n);
            let expected = ref_gray_to_4bpp(&src);
            let mut dst = vec![0u8; n * 4];
            gray_to_rgba(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "gray_to_rgba n={n} tier={perm}");
        }
    });
    std::eprintln!("gray_to_rgba: {report}");
}

#[test]
fn permutation_gray_alpha_to_rgba() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_2bpp(n);
            let expected = ref_gray_alpha_to_4bpp(&src);
            let mut dst = vec![0u8; n * 4];
            gray_alpha_to_rgba(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "gray_alpha_to_rgba n={n} tier={perm}");
        }
    });
    std::eprintln!("gray_alpha_to_rgba: {report}");
}

// -----------------------------------------------------------------------
// Unaligned buffer tests — ensure no function panics or produces
// incorrect results when buffers are not naturally aligned.
// Uses a differential approach: aligned vs unaligned must match.
// -----------------------------------------------------------------------

/// Create a buffer of `len` bytes at an address that is NOT 4-byte aligned.
/// Returns (backing_vec, offset) so the caller can borrow `buf[off..off+len]`.
fn make_unaligned_buf(len: usize) -> (Vec<u8>, usize) {
    let mut buf = vec![0u8; len + 4];
    let base = buf.as_ptr() as usize;
    let offset = match base % 4 {
        0 => 1,
        1 => 0,
        2 => 1,
        3 => 2,
        _ => unreachable!(),
    };
    debug_assert_ne!((base + offset) % 4, 0, "should be misaligned");
    for i in 0..len {
        buf[offset + i] = (i % 251) as u8;
    }
    (buf, offset)
}

/// Generate unaligned tests for in-place byte functions.
/// Runs the function on both aligned and unaligned buffers with identical
/// data, verifying the results match across all SIMD tiers.
macro_rules! unaligned_inplace_tests {
    ($($test_name:ident: $fn:path, $bpp:expr;)*) => {$(
        #[test]
        fn $test_name() {
            let report = for_each_token_permutation(policy(), |perm| {
                for &n in TEST_PIXEL_COUNTS {
                    let byte_len = n * $bpp;
                    let mut aligned: Vec<u8> = (0..byte_len).map(|i| (i % 251) as u8).collect();
                    $fn(&mut aligned).unwrap();
                    let (mut buf, off) = make_unaligned_buf(byte_len);
                    $fn(&mut buf[off..off + byte_len]).unwrap();
                    assert_eq!(
                        &buf[off..off + byte_len], &aligned[..],
                        "{} n={n} tier={perm}", stringify!($test_name)
                    );
                }
            });
            std::eprintln!("{}: {report}", stringify!($test_name));
        }
    )*};
}

/// Generate unaligned tests for copy byte functions.
/// Both source and destination buffers are misaligned.
macro_rules! unaligned_copy_tests {
    ($($test_name:ident: $fn:path, $src_bpp:expr, $dst_bpp:expr;)*) => {$(
        #[test]
        fn $test_name() {
            let report = for_each_token_permutation(policy(), |perm| {
                for &n in TEST_PIXEL_COUNTS {
                    let src_len = n * $src_bpp;
                    let dst_len = n * $dst_bpp;
                    let src: Vec<u8> = (0..src_len).map(|i| (i % 251) as u8).collect();
                    let mut aligned_dst = vec![0u8; dst_len];
                    $fn(&src, &mut aligned_dst).unwrap();
                    let (src_buf, src_off) = make_unaligned_buf(src_len);
                    let (mut dst_buf, dst_off) = make_unaligned_buf(dst_len);
                    $fn(
                        &src_buf[src_off..src_off + src_len],
                        &mut dst_buf[dst_off..dst_off + dst_len],
                    ).unwrap();
                    assert_eq!(
                        &dst_buf[dst_off..dst_off + dst_len], &aligned_dst[..],
                        "{} n={n} tier={perm}", stringify!($test_name)
                    );
                }
            });
            std::eprintln!("{}: {report}", stringify!($test_name));
        }
    )*};
}

// --- Core in-place functions ---
unaligned_inplace_tests! {
    unaligned_swap_br_inplace: rgba_to_bgra_inplace, 4;
    unaligned_fill_alpha_rgba: fill_alpha_rgba, 4;
    unaligned_fill_alpha_argb: fill_alpha_argb, 4;
    unaligned_swap_bgr_inplace: rgb_to_bgr_inplace, 3;
    unaligned_argb_to_rgba_inplace: argb_to_rgba_inplace, 4;
    unaligned_rgba_to_argb_inplace: rgba_to_argb_inplace, 4;
    unaligned_argb_to_bgra_inplace: argb_to_bgra_inplace, 4;
}

// --- Core copy functions ---
unaligned_copy_tests! {
    unaligned_copy_swap_br: rgba_to_bgra, 4, 4;
    unaligned_rgb_to_bgra: rgb_to_bgra, 3, 4;
    unaligned_rgb_to_rgba: rgb_to_rgba, 3, 4;
    unaligned_gray_to_rgba: gray_to_rgba, 1, 4;
    unaligned_gray_alpha_to_rgba: gray_alpha_to_rgba, 2, 4;
    unaligned_rgb_to_bgr: rgb_to_bgr, 3, 3;
    unaligned_rgba_to_rgb: rgba_to_rgb, 4, 3;
    unaligned_bgra_to_rgb: bgra_to_rgb, 4, 3;
    unaligned_argb_to_rgba: argb_to_rgba, 4, 4;
    unaligned_rgba_to_argb: rgba_to_argb, 4, 4;
    unaligned_argb_to_bgra: argb_to_bgra, 4, 4;
    unaligned_rgb_to_argb: rgb_to_argb, 3, 4;
    unaligned_rgb_to_abgr: rgb_to_abgr, 3, 4;
    unaligned_argb_to_rgb: argb_to_rgb, 4, 3;
    unaligned_argb_to_bgr: argb_to_bgr, 4, 3;
    unaligned_gray_to_argb: gray_to_argb, 1, 4;
    unaligned_gray_alpha_to_argb: gray_alpha_to_argb, 2, 4;
}

// -----------------------------------------------------------------------
// Strided variants — also tested at every tier
// -----------------------------------------------------------------------

#[test]
fn permutation_strided_swap_br() {
    let report = for_each_token_permutation(policy(), |perm| {
        // 10 pixels wide, stride 48 bytes (12 pixels × 4bpp), 4 rows
        let w = 10;
        let h = 4;
        let stride = 48;
        let mut buf = vec![0xCCu8; stride * h];
        // Fill active area with known data
        for y in 0..h {
            for x in 0..w {
                let i = y * stride + x * 4;
                buf[i] = (y * w + x) as u8;
                buf[i + 1] = 100;
                buf[i + 2] = 200;
                buf[i + 3] = 255;
            }
        }
        let orig = buf.clone();
        rgba_to_bgra_inplace_strided(&mut buf, w, h, stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let i = y * stride + x * 4;
                let o = &orig[i..i + 4];
                assert_eq!(
                    [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]],
                    [o[2], o[1], o[0], o[3]],
                    "strided swap y={y} x={x} tier={perm}"
                );
            }
            // Padding untouched
            for i in (w * 4)..stride {
                assert_eq!(
                    buf[y * stride + i],
                    0xCC,
                    "padding corrupted y={y} i={i} tier={perm}"
                );
            }
        }
    });
    std::eprintln!("strided_swap_br: {report}");
}

#[test]
fn permutation_strided_copy() {
    let report = for_each_token_permutation(policy(), |perm| {
        let w = 10;
        let h = 3;
        let src_stride = w * 3 + 6; // 6 bytes padding per row
        let dst_stride = w * 4 + 8; // 8 bytes padding per row
        let src = make_3bpp(src_stride / 3 * h); // oversized, use stride
        let mut dst = vec![0xCCu8; dst_stride * h];
        rgb_to_bgra_strided(&src, &mut dst, w, h, src_stride, dst_stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let si = y * src_stride + x * 3;
                let di = y * dst_stride + x * 4;
                assert_eq!(
                    [dst[di], dst[di + 1], dst[di + 2], dst[di + 3]],
                    [src[si + 2], src[si + 1], src[si], 255],
                    "strided_copy y={y} x={x} tier={perm}"
                );
            }
        }
    });
    std::eprintln!("strided_copy: {report}");
}

#[test]
fn permutation_tight_strides_preserve_trailing_bytes() {
    let report = for_each_token_permutation(policy(), |perm| {
        let width = 19;
        let height = 3;
        let pixels = width * height;
        // Reserve at least one extra pixel so a whole-slice pass would write past the image.
        let trailer = [0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6, 0x07, 0x18];

        let mut rgba = make_4bpp(pixels);
        let swapped = ref_swap_br(&rgba);
        rgba.extend_from_slice(&trailer);
        rgba_to_bgra_inplace_strided(&mut rgba, width, height, width * 4).unwrap();
        assert_eq!(&rgba[..pixels * 4], swapped, "in-place tier={perm}");
        assert_eq!(&rgba[pixels * 4..], &trailer, "in-place tier={perm}");

        let mut rgb = make_3bpp(pixels);
        let expanded = ref_rgb_to_bgra(&rgb);
        rgb.extend_from_slice(&trailer);
        let mut bgra = vec![0; pixels * 4];
        bgra.extend_from_slice(&trailer);
        rgb_to_bgra_strided(&rgb, &mut bgra, width, height, width * 3, width * 4).unwrap();
        assert_eq!(&bgra[..pixels * 4], expanded, "expanded tier={perm}");
        assert_eq!(&bgra[pixels * 4..], &trailer, "expanded tier={perm}");
    });
    std::eprintln!("tight_strides: {report}");
}

#[test]
fn integer_sample_operations_are_available_in_every_build() {
    let mut rgb = [0; 3];
    gray_to_rgb(&[73], &mut rgb).unwrap();
    assert_eq!(rgb, [73, 73, 73]);

    let mut luma = [0];
    rgb_to_gray_bt709(&[255, 0, 0], &mut luma).unwrap();
    assert_eq!(luma, [54]);

    let mut wide = [0; 2];
    convert_u8_to_u16(&[128], &mut wide).unwrap();
    assert_eq!(u16::from_ne_bytes(wide), 32896);
    convert_u16_to_u8(&wide, &mut luma).unwrap();
    assert_eq!(luma, [128]);

    let mut rgba = [200, 100, 50, 128];
    premultiply_alpha_rgba_u8(&mut rgba).unwrap();
    assert_eq!(rgba, [100, 50, 25, 128]);
}

#[test]
fn permutation_strided_fill_alpha() {
    let report = for_each_token_permutation(policy(), |perm| {
        let w = 8;
        let h = 3;
        let stride = w * 4 + 12;
        let mut buf = vec![0u8; stride * h];
        // Set some non-255 alpha values
        for y in 0..h {
            for x in 0..w {
                let i = y * stride + x * 4;
                buf[i] = 10;
                buf[i + 1] = 20;
                buf[i + 2] = 30;
                buf[i + 3] = (x * 10) as u8; // varying alpha
            }
        }
        fill_alpha_rgba_strided(&mut buf, w, h, stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let i = y * stride + x * 4;
                assert_eq!(
                    buf[i + 3],
                    255,
                    "strided fill_alpha y={y} x={x} tier={perm}"
                );
                // RGB untouched
                assert_eq!(buf[i], 10);
                assert_eq!(buf[i + 1], 20);
                assert_eq!(buf[i + 2], 30);
            }
        }
    });
    std::eprintln!("strided_fill_alpha: {report}");
}

#[test]
fn permutation_strided_gray_and_gray_alpha() {
    let report = for_each_token_permutation(policy(), |perm| {
        let w = 12;
        let h = 3;

        // Gray → RGBA strided
        let src_stride = w + 4;
        let dst_stride = w * 4 + 8;
        let src: Vec<u8> = (0..src_stride * h).map(|i| (i % 251) as u8).collect();
        let mut dst = vec![0u8; dst_stride * h];
        gray_to_rgba_strided(&src, &mut dst, w, h, src_stride, dst_stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let g = src[y * src_stride + x];
                let di = y * dst_stride + x * 4;
                assert_eq!(
                    [dst[di], dst[di + 1], dst[di + 2], dst[di + 3]],
                    [g, g, g, 255],
                    "strided gray y={y} x={x} tier={perm}"
                );
            }
        }

        // GrayAlpha → RGBA strided
        let src_stride2 = w * 2 + 6;
        let src2: Vec<u8> = (0..src_stride2 * h).map(|i| (i % 251) as u8).collect();
        let mut dst2 = vec![0u8; dst_stride * h];
        gray_alpha_to_rgba_strided(&src2, &mut dst2, w, h, src_stride2, dst_stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let si = y * src_stride2 + x * 2;
                let g = src2[si];
                let a = src2[si + 1];
                let di = y * dst_stride + x * 4;
                assert_eq!(
                    [dst2[di], dst2[di + 1], dst2[di + 2], dst2[di + 3]],
                    [g, g, g, a],
                    "strided gray_alpha y={y} x={x} tier={perm}"
                );
            }
        }
    });
    std::eprintln!("strided_gray: {report}");
}

// -----------------------------------------------------------------------
// 3bpp swap and 4→3 strip — SIMD-dispatched, tested at every tier
// -----------------------------------------------------------------------

fn ref_swap_bgr(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    for px in out.as_chunks_mut::<3>().0.iter_mut() {
        px.swap(0, 2);
    }
    out
}

fn ref_rgba_to_rgb(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 4;
    let mut out = vec![0u8; n * 3];
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
    }
    out
}

fn ref_bgra_to_rgb(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 4;
    let mut out = vec![0u8; n * 3];
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
    }
    out
}

#[test]
fn permutation_swap_bgr_inplace() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let mut data = make_3bpp(n);
            let expected = ref_swap_bgr(&data);
            rgb_to_bgr_inplace(&mut data).unwrap();
            assert_eq!(data, expected, "swap_bgr_inplace n={n} tier={perm}");
        }
    });
    std::eprintln!("swap_bgr_inplace: {report}");
}

#[test]
fn permutation_copy_swap_bgr() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_3bpp(n);
            let expected = ref_swap_bgr(&src);
            let mut dst = vec![0u8; n * 3];
            rgb_to_bgr(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "copy_swap_bgr n={n} tier={perm}");
        }
    });
    std::eprintln!("copy_swap_bgr: {report}");
}

#[test]
fn permutation_rgba_to_rgb() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_4bpp(n);
            let expected = ref_rgba_to_rgb(&src);
            let mut dst = vec![0u8; n * 3];
            rgba_to_rgb(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "rgba_to_rgb n={n} tier={perm}");
        }
    });
    std::eprintln!("rgba_to_rgb: {report}");
}

#[test]
fn permutation_bgra_to_rgb() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_4bpp(n);
            let expected = ref_bgra_to_rgb(&src);
            let mut dst = vec![0u8; n * 3];
            bgra_to_rgb(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "bgra_to_rgb n={n} tier={perm}");
        }
    });
    std::eprintln!("bgra_to_rgb: {report}");
}

#[test]
fn permutation_strided_3bpp_and_strip() {
    let report = for_each_token_permutation(policy(), |perm| {
        let w = 10;
        let h = 3;

        // 3bpp swap strided
        let stride_3 = w * 3 + 6;
        let mut buf = vec![0xCCu8; stride_3 * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * stride_3 + x * 3;
                buf[i] = (y * w + x) as u8;
                buf[i + 1] = 100;
                buf[i + 2] = 200;
            }
        }
        let orig = buf.clone();
        rgb_to_bgr_inplace_strided(&mut buf, w, h, stride_3).unwrap();
        for y in 0..h {
            for x in 0..w {
                let i = y * stride_3 + x * 3;
                assert_eq!(
                    [buf[i], buf[i + 1], buf[i + 2]],
                    [orig[i + 2], orig[i + 1], orig[i]],
                    "strided 3bpp swap y={y} x={x} tier={perm}"
                );
            }
        }

        // 4→3 strided (RGBA→RGB)
        let src_stride = w * 4 + 8;
        let dst_stride = w * 3 + 6;
        let src4: Vec<u8> = (0..src_stride * h).map(|i| (i % 251) as u8).collect();
        let mut dst3 = vec![0u8; dst_stride * h];
        rgba_to_rgb_strided(&src4, &mut dst3, w, h, src_stride, dst_stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let si = y * src_stride + x * 4;
                let di = y * dst_stride + x * 3;
                assert_eq!(
                    [dst3[di], dst3[di + 1], dst3[di + 2]],
                    [src4[si], src4[si + 1], src4[si + 2]],
                    "strided rgba_to_rgb y={y} x={x} tier={perm}"
                );
            }
        }

        // 4→3 strided (BGRA→RGB)
        let mut dst3b = vec![0u8; dst_stride * h];
        bgra_to_rgb_strided(&src4, &mut dst3b, w, h, src_stride, dst_stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let si = y * src_stride + x * 4;
                let di = y * dst_stride + x * 3;
                assert_eq!(
                    [dst3b[di], dst3b[di + 1], dst3b[di + 2]],
                    [src4[si + 2], src4[si + 1], src4[si]],
                    "strided bgra_to_rgb y={y} x={x} tier={perm}"
                );
            }
        }
    });
    std::eprintln!("strided_3bpp_and_strip: {report}");
}

// -----------------------------------------------------------------------
// ARGB/XRGB operations
// -----------------------------------------------------------------------

fn ref_rotate_left(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    for px in out.as_chunks_mut::<4>().0.iter_mut() {
        let a = px[0];
        px[0] = px[1];
        px[1] = px[2];
        px[2] = px[3];
        px[3] = a;
    }
    out
}

fn ref_rotate_right(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    for px in out.as_chunks_mut::<4>().0.iter_mut() {
        let d = px[3];
        px[3] = px[2];
        px[2] = px[1];
        px[1] = px[0];
        px[0] = d;
    }
    out
}

fn ref_reverse_4bpp(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    for px in out.as_chunks_mut::<4>().0.iter_mut() {
        px.reverse();
    }
    out
}

fn ref_fill_alpha_first(data: &[u8]) -> Vec<u8> {
    let mut out = data.to_vec();
    for px in out.as_chunks_mut::<4>().0.iter_mut() {
        px[0] = 255;
    }
    out
}

fn ref_rgb_to_argb(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 3;
    let mut out = vec![0u8; n * 4];
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = 255;
        d[1] = s[0];
        d[2] = s[1];
        d[3] = s[2];
    }
    out
}

fn ref_rgb_to_abgr(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 3;
    let mut out = vec![0u8; n * 4];
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = 255;
        d[1] = s[2];
        d[2] = s[1];
        d[3] = s[0];
    }
    out
}

fn ref_argb_to_rgb(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 4;
    let mut out = vec![0u8; n * 3];
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[1];
        d[1] = s[2];
        d[2] = s[3];
    }
    out
}

fn ref_argb_to_bgr(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 4;
    let mut out = vec![0u8; n * 3];
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[3];
        d[1] = s[2];
        d[2] = s[1];
    }
    out
}

fn ref_gray_to_argb(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len() * 4];
    for (s, d) in src.iter().zip(out.as_chunks_mut::<4>().0.iter_mut()) {
        d[0] = 255;
        d[1] = *s;
        d[2] = *s;
        d[3] = *s;
    }
    out
}

fn ref_gray_alpha_to_argb(src: &[u8]) -> Vec<u8> {
    let n = src.len() / 2;
    let mut out = vec![0u8; n * 4];
    for (s, d) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[1];
        d[1] = s[0];
        d[2] = s[0];
        d[3] = s[0];
    }
    out
}

#[test]
fn permutation_argb_to_rgba_inplace() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let mut data = make_4bpp(n);
            let expected = ref_rotate_left(&data);
            argb_to_rgba_inplace(&mut data).unwrap();
            assert_eq!(data, expected, "argb_to_rgba_inplace n={n} tier={perm}");
        }
    });
    std::eprintln!("argb_to_rgba_inplace: {report}");
}

#[test]
fn permutation_argb_to_rgba_copy() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_4bpp(n);
            let expected = ref_rotate_left(&src);
            let mut dst = vec![0u8; n * 4];
            argb_to_rgba(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "argb_to_rgba n={n} tier={perm}");
        }
    });
    std::eprintln!("argb_to_rgba: {report}");
}

#[test]
fn permutation_rgba_to_argb_inplace() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let mut data = make_4bpp(n);
            let expected = ref_rotate_right(&data);
            rgba_to_argb_inplace(&mut data).unwrap();
            assert_eq!(data, expected, "rgba_to_argb_inplace n={n} tier={perm}");
        }
    });
    std::eprintln!("rgba_to_argb_inplace: {report}");
}

#[test]
fn permutation_rgba_to_argb_copy() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_4bpp(n);
            let expected = ref_rotate_right(&src);
            let mut dst = vec![0u8; n * 4];
            rgba_to_argb(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "rgba_to_argb n={n} tier={perm}");
        }
    });
    std::eprintln!("rgba_to_argb: {report}");
}

#[test]
fn permutation_argb_to_bgra_inplace() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let mut data = make_4bpp(n);
            let expected = ref_reverse_4bpp(&data);
            argb_to_bgra_inplace(&mut data).unwrap();
            assert_eq!(data, expected, "argb_to_bgra_inplace n={n} tier={perm}");
        }
    });
    std::eprintln!("argb_to_bgra_inplace: {report}");
}

#[test]
fn permutation_argb_to_bgra_copy() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_4bpp(n);
            let expected = ref_reverse_4bpp(&src);
            let mut dst = vec![0u8; n * 4];
            argb_to_bgra(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "argb_to_bgra n={n} tier={perm}");
        }
    });
    std::eprintln!("argb_to_bgra: {report}");
}

#[test]
fn permutation_fill_alpha_argb() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let mut data = make_4bpp(n);
            let expected = ref_fill_alpha_first(&data);
            fill_alpha_argb(&mut data).unwrap();
            assert_eq!(data, expected, "fill_alpha_argb n={n} tier={perm}");
        }
    });
    std::eprintln!("fill_alpha_argb: {report}");
}

#[test]
fn permutation_rgb_to_argb() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_3bpp(n);
            let expected = ref_rgb_to_argb(&src);
            let mut dst = vec![0u8; n * 4];
            rgb_to_argb(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "rgb_to_argb n={n} tier={perm}");
        }
    });
    std::eprintln!("rgb_to_argb: {report}");
}

#[test]
fn permutation_rgb_to_abgr() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_3bpp(n);
            let expected = ref_rgb_to_abgr(&src);
            let mut dst = vec![0u8; n * 4];
            rgb_to_abgr(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "rgb_to_abgr n={n} tier={perm}");
        }
    });
    std::eprintln!("rgb_to_abgr: {report}");
}

#[test]
fn permutation_argb_to_rgb() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_4bpp(n);
            let expected = ref_argb_to_rgb(&src);
            let mut dst = vec![0u8; n * 3];
            argb_to_rgb(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "argb_to_rgb n={n} tier={perm}");
        }
    });
    std::eprintln!("argb_to_rgb: {report}");
}

#[test]
fn permutation_argb_to_bgr() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_4bpp(n);
            let expected = ref_argb_to_bgr(&src);
            let mut dst = vec![0u8; n * 3];
            argb_to_bgr(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "argb_to_bgr n={n} tier={perm}");
        }
    });
    std::eprintln!("argb_to_bgr: {report}");
}

#[test]
fn permutation_gray_to_argb() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_1bpp(n);
            let expected = ref_gray_to_argb(&src);
            let mut dst = vec![0u8; n * 4];
            gray_to_argb(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "gray_to_argb n={n} tier={perm}");
        }
    });
    std::eprintln!("gray_to_argb: {report}");
}

#[test]
fn permutation_gray_alpha_to_argb() {
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let src = make_2bpp(n);
            let expected = ref_gray_alpha_to_argb(&src);
            let mut dst = vec![0u8; n * 4];
            gray_alpha_to_argb(&src, &mut dst).unwrap();
            assert_eq!(dst, expected, "gray_alpha_to_argb n={n} tier={perm}");
        }
    });
    std::eprintln!("gray_alpha_to_argb: {report}");
}

#[test]
fn permutation_argb_roundtrip() {
    // ARGB→RGBA→ARGB roundtrip
    let report = for_each_token_permutation(policy(), |perm| {
        for &n in TEST_PIXEL_COUNTS {
            let original = make_4bpp(n);
            let mut data = original.clone();
            argb_to_rgba_inplace(&mut data).unwrap();
            rgba_to_argb_inplace(&mut data).unwrap();
            assert_eq!(data, original, "rotate roundtrip n={n} tier={perm}");
        }
    });
    std::eprintln!("argb_roundtrip: {report}");
}

#[test]
fn permutation_strided_argb() {
    let report = for_each_token_permutation(policy(), |perm| {
        let w = 10;
        let h = 4;
        let stride = 48;

        // ARGB→RGBA strided inplace
        let mut buf = vec![0xCCu8; stride * h];
        for y in 0..h {
            for x in 0..w {
                let i = y * stride + x * 4;
                buf[i] = (y * w + x) as u8; // A
                buf[i + 1] = 100; // R
                buf[i + 2] = 150; // G
                buf[i + 3] = 200; // B
            }
        }
        let orig = buf.clone();
        argb_to_rgba_inplace_strided(&mut buf, w, h, stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let i = y * stride + x * 4;
                let o = &orig[i..i + 4];
                assert_eq!(
                    [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]],
                    [o[1], o[2], o[3], o[0]],
                    "strided argb_to_rgba y={y} x={x} tier={perm}"
                );
            }
            // Padding untouched
            for i in (w * 4)..stride {
                assert_eq!(
                    buf[y * stride + i],
                    0xCC,
                    "padding corrupted y={y} i={i} tier={perm}"
                );
            }
        }

        // ARGB→BGRA strided (reverse)
        let mut buf2 = orig.clone();
        argb_to_bgra_inplace_strided(&mut buf2, w, h, stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let i = y * stride + x * 4;
                let o = &orig[i..i + 4];
                assert_eq!(
                    [buf2[i], buf2[i + 1], buf2[i + 2], buf2[i + 3]],
                    [o[3], o[2], o[1], o[0]],
                    "strided argb_to_bgra y={y} x={x} tier={perm}"
                );
            }
        }

        // fill_alpha_argb strided
        let mut buf3 = orig.clone();
        fill_alpha_argb_strided(&mut buf3, w, h, stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let i = y * stride + x * 4;
                assert_eq!(
                    buf3[i], 255,
                    "strided fill_alpha_argb y={y} x={x} tier={perm}"
                );
                assert_eq!(buf3[i + 1], orig[i + 1]);
                assert_eq!(buf3[i + 2], orig[i + 2]);
                assert_eq!(buf3[i + 3], orig[i + 3]);
            }
        }
    });
    std::eprintln!("strided_argb: {report}");
}

#[test]
fn permutation_strided_argb_cross_bpp() {
    let report = for_each_token_permutation(policy(), |perm| {
        let w = 10;
        let h = 3;

        // RGB→ARGB strided
        let src_stride = w * 3 + 6;
        let dst_stride = w * 4 + 8;
        let src = make_3bpp(src_stride / 3 * h);
        let mut dst = vec![0xCCu8; dst_stride * h];
        rgb_to_argb_strided(&src, &mut dst, w, h, src_stride, dst_stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let si = y * src_stride + x * 3;
                let di = y * dst_stride + x * 4;
                assert_eq!(
                    [dst[di], dst[di + 1], dst[di + 2], dst[di + 3]],
                    [255, src[si], src[si + 1], src[si + 2]],
                    "strided rgb_to_argb y={y} x={x} tier={perm}"
                );
            }
        }

        // ARGB→RGB strided
        let src_stride4 = w * 4 + 8;
        let dst_stride3 = w * 3 + 6;
        let src4: Vec<u8> = (0..src_stride4 * h).map(|i| (i % 251) as u8).collect();
        let mut dst3 = vec![0u8; dst_stride3 * h];
        argb_to_rgb_strided(&src4, &mut dst3, w, h, src_stride4, dst_stride3).unwrap();
        for y in 0..h {
            for x in 0..w {
                let si = y * src_stride4 + x * 4;
                let di = y * dst_stride3 + x * 3;
                assert_eq!(
                    [dst3[di], dst3[di + 1], dst3[di + 2]],
                    [src4[si + 1], src4[si + 2], src4[si + 3]],
                    "strided argb_to_rgb y={y} x={x} tier={perm}"
                );
            }
        }

        // Gray→ARGB strided
        let src_stride1 = w + 4;
        let gray: Vec<u8> = (0..src_stride1 * h).map(|i| (i % 251) as u8).collect();
        let mut dst_ga = vec![0u8; dst_stride * h];
        gray_to_argb_strided(&gray, &mut dst_ga, w, h, src_stride1, dst_stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let g = gray[y * src_stride1 + x];
                let di = y * dst_stride + x * 4;
                assert_eq!(
                    [dst_ga[di], dst_ga[di + 1], dst_ga[di + 2], dst_ga[di + 3]],
                    [255, g, g, g],
                    "strided gray_to_argb y={y} x={x} tier={perm}"
                );
            }
        }

        // GrayAlpha→ARGB strided
        let src_stride2 = w * 2 + 6;
        let ga: Vec<u8> = (0..src_stride2 * h).map(|i| (i % 251) as u8).collect();
        let mut dst_gaa = vec![0u8; dst_stride * h];
        gray_alpha_to_argb_strided(&ga, &mut dst_gaa, w, h, src_stride2, dst_stride).unwrap();
        for y in 0..h {
            for x in 0..w {
                let si = y * src_stride2 + x * 2;
                let g = ga[si];
                let a = ga[si + 1];
                let di = y * dst_stride + x * 4;
                assert_eq!(
                    [
                        dst_gaa[di],
                        dst_gaa[di + 1],
                        dst_gaa[di + 2],
                        dst_gaa[di + 3]
                    ],
                    [a, g, g, g],
                    "strided gray_alpha_to_argb y={y} x={x} tier={perm}"
                );
            }
        }
    });
    std::eprintln!("strided_argb_cross_bpp: {report}");
}

// -----------------------------------------------------------------------
// Gray layout conversions (no luma weights)
// -----------------------------------------------------------------------

mod integer_sample_tests {
    use super::*;

    #[test]
    fn permutation_gray_to_rgb() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_1bpp(n);
                let mut dst = vec![0u8; n * 3];
                gray_to_rgb(&src, &mut dst).unwrap();
                for (i, &g) in src.iter().enumerate() {
                    let d = &dst[i * 3..i * 3 + 3];
                    assert_eq!(d, &[g, g, g], "gray_to_rgb n={n} i={i} tier={perm}");
                }
            }
        });
        std::eprintln!("gray_to_rgb: {report}");
    }

    #[test]
    fn permutation_gray_alpha_to_rgb() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_2bpp(n);
                let mut dst = vec![0u8; n * 3];
                gray_alpha_to_rgb(&src, &mut dst).unwrap();
                for i in 0..n {
                    let g = src[i * 2];
                    let d = &dst[i * 3..i * 3 + 3];
                    assert_eq!(d, &[g, g, g], "gray_alpha_to_rgb n={n} i={i} tier={perm}");
                }
            }
        });
        std::eprintln!("gray_alpha_to_rgb: {report}");
    }

    #[test]
    fn permutation_gray_to_gray_alpha() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_1bpp(n);
                let mut dst = vec![0u8; n * 2];
                gray_to_gray_alpha(&src, &mut dst).unwrap();
                for (i, &g) in src.iter().enumerate() {
                    assert_eq!(dst[i * 2], g, "gray_to_ga gray n={n} i={i} tier={perm}");
                    assert_eq!(
                        dst[i * 2 + 1],
                        255,
                        "gray_to_ga alpha n={n} i={i} tier={perm}"
                    );
                }
            }
        });
        std::eprintln!("gray_to_gray_alpha: {report}");
    }

    #[test]
    fn permutation_gray_alpha_to_gray() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_2bpp(n);
                let mut dst = vec![0u8; n];
                gray_alpha_to_gray(&src, &mut dst).unwrap();
                for i in 0..n {
                    assert_eq!(dst[i], src[i * 2], "ga_to_gray n={n} i={i} tier={perm}");
                }
            }
        });
        std::eprintln!("gray_alpha_to_gray: {report}");
    }

    #[test]
    fn identity_gray_roundtrip_rgb() {
        let src: Vec<u8> = (0..=255).collect();
        let mut rgb = vec![0u8; 256 * 3];
        let mut dst = vec![0u8; 256];
        gray_to_rgb(&src, &mut rgb).unwrap();
        rgb_to_gray_identity(&rgb, &mut dst).unwrap();
        assert_eq!(src, dst, "gray→rgb→gray_identity roundtrip failed");
    }

    #[test]
    fn identity_gray_roundtrip_rgba() {
        let src: Vec<u8> = (0..=255).collect();
        let mut rgba = vec![0u8; 256 * 4];
        let mut dst = vec![0u8; 256];
        gray_to_rgba(&src, &mut rgba).unwrap();
        rgba_to_gray_identity(&rgba, &mut dst).unwrap();
        assert_eq!(src, dst, "gray→rgba→gray_identity roundtrip failed");
    }

    #[test]
    fn permutation_rgba_to_gray_identity() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_4bpp(n);
                let mut dst = vec![0u8; n];
                rgba_to_gray_identity(&src, &mut dst).unwrap();
                for i in 0..n {
                    assert_eq!(dst[i], src[i * 4], "rgba_to_gray n={n} i={i} tier={perm}");
                }
            }
        });
        std::eprintln!("rgba_to_gray_identity: {report}");
    }

    #[test]
    fn permutation_rgb_to_gray_identity() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_3bpp(n);
                let mut dst = vec![0u8; n];
                rgb_to_gray_identity(&src, &mut dst).unwrap();
                for i in 0..n {
                    assert_eq!(dst[i], src[i * 3], "rgb_to_gray n={n} i={i} tier={perm}");
                }
            }
        });
        std::eprintln!("rgb_to_gray_identity: {report}");
    }

    // -----------------------------------------------------------------------
    // Weighted luma conversions
    // -----------------------------------------------------------------------

    fn ref_luma_3bpp(src: &[u8], w_r: u16, w_g: u16, w_b: u16) -> Vec<u8> {
        src.as_chunks::<3>()
            .0
            .iter()
            .map(|px| {
                ((px[0] as u16 * w_r + px[1] as u16 * w_g + px[2] as u16 * w_b + 128) >> 8) as u8
            })
            .collect()
    }

    fn ref_luma_4bpp(src: &[u8], w_r: u16, w_g: u16, w_b: u16) -> Vec<u8> {
        src.as_chunks::<4>()
            .0
            .iter()
            .map(|px| {
                ((px[0] as u16 * w_r + px[1] as u16 * w_g + px[2] as u16 * w_b + 128) >> 8) as u8
            })
            .collect()
    }

    /// Verify that for each matrix, gray→rgb→gray is identity (weights sum to 256).
    #[test]
    fn luma_roundtrip_identity() {
        type LumaEntry = (
            fn(&[u8], &mut [u8]) -> Result<(), SizeError>,
            &'static str,
            u16,
            u16,
            u16,
        );
        let matrices: &[LumaEntry] = &[
            (rgb_to_gray_bt709, "BT.709", 54, 183, 19),
            (rgb_to_gray_bt601, "BT.601", 77, 150, 29),
            (rgb_to_gray_bt2020, "BT.2020", 67, 174, 15),
        ];
        for &(luma_fn, name, wr, wg, wb) in matrices {
            assert_eq!(wr + wg + wb, 256, "weights for {name} don't sum to 256");
            // gray → rgb (R=G=B=v) → luma should give back v
            let src: Vec<u8> = (0..=255).collect();
            let mut rgb = vec![0u8; 256 * 3];
            gray_to_rgb(&src, &mut rgb).unwrap();
            let mut dst = vec![0u8; 256];
            luma_fn(&rgb, &mut dst).unwrap();
            assert_eq!(src, dst, "gray→rgb→gray roundtrip failed for {name}");
        }
    }

    #[test]
    fn permutation_rgba_to_gray_bt709() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_4bpp(n);
                let expected = ref_luma_4bpp(&src, 54, 183, 19);
                let mut dst = vec![0u8; n];
                rgba_to_gray_bt709(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "rgba_to_gray_bt709 n={n} tier={perm}");
            }
        });
        std::eprintln!("rgba_to_gray_bt709: {report}");
    }

    #[test]
    fn permutation_bgra_to_gray_bt709() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_4bpp(n);
                let expected = ref_luma_4bpp(&src, 19, 183, 54);
                let mut dst = vec![0u8; n];
                bgra_to_gray_bt709(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "bgra_to_gray_bt709 n={n} tier={perm}");
            }
        });
        std::eprintln!("bgra_to_gray_bt709: {report}");
    }

    #[test]
    fn permutation_rgb_to_gray_bt709() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_3bpp(n);
                let expected = ref_luma_3bpp(&src, 54, 183, 19);
                let mut dst = vec![0u8; n];
                rgb_to_gray_bt709(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "rgb_to_gray_bt709 n={n} tier={perm}");
            }
        });
        std::eprintln!("rgb_to_gray_bt709: {report}");
    }

    #[test]
    fn permutation_rgba_to_gray_bt601() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_4bpp(n);
                let expected = ref_luma_4bpp(&src, 77, 150, 29);
                let mut dst = vec![0u8; n];
                rgba_to_gray_bt601(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "rgba_to_gray_bt601 n={n} tier={perm}");
            }
        });
        std::eprintln!("rgba_to_gray_bt601: {report}");
    }

    #[test]
    fn permutation_rgba_to_gray_bt2020() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_PIXEL_COUNTS {
                let src = make_4bpp(n);
                let expected = ref_luma_4bpp(&src, 67, 174, 15);
                let mut dst = vec![0u8; n];
                rgba_to_gray_bt2020(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "rgba_to_gray_bt2020 n={n} tier={perm}");
            }
        });
        std::eprintln!("rgba_to_gray_bt2020: {report}");
    }

    #[test]
    fn luma_default_aliases() {
        let src = make_4bpp(16);
        let mut a = vec![0u8; 16];
        let mut b = vec![0u8; 16];
        rgba_to_gray(&src, &mut a).unwrap();
        rgba_to_gray_bt709(&src, &mut b).unwrap();
        assert_eq!(a, b, "rgba_to_gray should default to bt709");
    }

    // -----------------------------------------------------------------------
    // Depth conversions
    // -----------------------------------------------------------------------

    const TEST_ELEMENT_COUNTS: &[usize] =
        &[1, 2, 3, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 100, 255, 256];

    #[test]
    fn depth_u16_to_u8_nearest_exhaustive() {
        let src: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_ne_bytes).collect();
        let expected: Vec<u8> = (0..=65535u32).map(|v| ((v + 128) / 257) as u8).collect();
        let _ = for_each_token_permutation(policy(), |perm| {
            for width in [1, 7, 8, 17, 65536] {
                let mut dst = vec![0; 65536];
                for (s, d) in src.chunks(width * 2).zip(dst.chunks_mut(width)) {
                    convert_u16_to_u8(s, d).unwrap();
                }
                assert_eq!(dst, expected, "nearest u16→u8 width={width} tier={perm}");
            }
        });
    }

    #[test]
    fn depth_u8_to_u16_roundtrip_exhaustive() {
        // u8 → u16 → u8 must be exact identity for all 256 values
        let src: Vec<u8> = (0..=255).collect();
        let mut mid = vec![0u8; 256 * 2];
        let mut dst = vec![0u8; 256];
        convert_u8_to_u16(&src, &mut mid).unwrap();
        convert_u16_to_u8(&mid, &mut dst).unwrap();
        assert_eq!(src, dst, "u8→u16→u8 roundtrip failed");

        // Check boundary values
        let words = mid.as_chunks::<2>().0;
        assert_eq!(u16::from_ne_bytes(words[0]), 0);
        assert_eq!(u16::from_ne_bytes(words[255]), 65535);
    }

    #[test]
    fn permutation_depth_u8_u16() {
        let report = for_each_token_permutation(policy(), |perm| {
            for &n in TEST_ELEMENT_COUNTS {
                let src: Vec<u8> = (0..n).map(|i| (i % 256) as u8).collect();
                let mut mid = vec![0u8; n * 2];
                convert_u8_to_u16(&src, &mut mid).unwrap();
                // Check each value
                for (j, (&s, &word)) in src.iter().zip(mid.as_chunks::<2>().0).enumerate() {
                    assert_eq!(
                        u16::from_ne_bytes(word),
                        u16::from(s) * 257,
                        "u8→u16 n={n} i={j} tier={perm}"
                    );
                }
                // Roundtrip
                let mut dst = vec![0u8; n];
                convert_u16_to_u8(&mid, &mut dst).unwrap();
                assert_eq!(src, dst, "u8→u16→u8 roundtrip n={n} tier={perm}");
            }
        });
        std::eprintln!("depth_u8_u16: {report}");
    }

    #[test]
    fn depth_size_errors() {
        // Empty source
        assert_eq!(
            convert_u8_to_u16(&[], &mut [0; 2]),
            Err(SizeError::NotPixelAligned)
        );
        // Source not aligned (u16 needs even bytes)
        assert_eq!(
            convert_u16_to_u8(&[0; 3], &mut [0; 2]),
            Err(SizeError::NotPixelAligned)
        );
        // Dest too small
        assert_eq!(
            convert_u8_to_u16(&[0; 4], &mut [0; 6]),
            Err(SizeError::PixelCountMismatch)
        );
    }

    // --- Unaligned integer sample copy tests ---
    unaligned_copy_tests! {
        unaligned_gray_to_rgb: gray_to_rgb, 1, 3;
        unaligned_gray_alpha_to_rgb: gray_alpha_to_rgb, 2, 3;
        unaligned_gray_to_gray_alpha: gray_to_gray_alpha, 1, 2;
        unaligned_gray_alpha_to_gray: gray_alpha_to_gray, 2, 1;
        unaligned_rgb_to_gray_identity: rgb_to_gray_identity, 3, 1;
        unaligned_rgba_to_gray_identity: rgba_to_gray_identity, 4, 1;
        unaligned_rgb_to_gray_bt709: rgb_to_gray_bt709, 3, 1;
        unaligned_rgba_to_gray_bt709: rgba_to_gray_bt709, 4, 1;
        unaligned_rgba_to_gray_bt601: rgba_to_gray_bt601, 4, 1;
        unaligned_rgba_to_gray_bt2020: rgba_to_gray_bt2020, 4, 1;
        unaligned_convert_u8_to_u16: convert_u8_to_u16, 1, 2;
        unaligned_convert_u16_to_u8: convert_u16_to_u8, 2, 1;
    }
}

// -----------------------------------------------------------------------
// Size validation
// -----------------------------------------------------------------------

#[test]
fn test_size_errors() {
    // Not pixel-aligned
    assert_eq!(
        rgba_to_bgra_inplace(&mut [0; 5]),
        Err(SizeError::NotPixelAligned)
    );
    assert_eq!(
        rgba_to_bgra_inplace(&mut [0; 0]),
        Err(SizeError::NotPixelAligned)
    );
    assert_eq!(
        rgb_to_bgr_inplace(&mut [0; 5]),
        Err(SizeError::NotPixelAligned)
    );
    assert_eq!(
        gray_alpha_to_rgba(&[0; 3], &mut [0; 8]),
        Err(SizeError::NotPixelAligned)
    );
    assert_eq!(
        fill_alpha_rgba(&mut [0; 5]),
        Err(SizeError::NotPixelAligned)
    );

    // Pixel count mismatch (src aligned, dst too small)
    assert_eq!(
        rgb_to_bgra(&[0; 6], &mut [0; 4]),
        Err(SizeError::PixelCountMismatch)
    );
    assert_eq!(
        gray_to_rgba(&[0; 3], &mut [0; 8]),
        Err(SizeError::PixelCountMismatch)
    );
    assert_eq!(
        rgba_to_rgb(&[0; 8], &mut [0; 3]),
        Err(SizeError::PixelCountMismatch)
    );
}

#[test]
fn packed_copy_rejects_unrepresentable_destination_extent() {
    // First pixel count whose four-byte destination would overflow usize.
    let max_pixels = usize::MAX / 4;
    assert_eq!(check_copy(max_pixels, 1, max_pixels * 4, 4), Ok(()));
    assert_eq!(
        check_copy(max_pixels + 1, 1, 4, 4),
        Err(SizeError::PixelCountMismatch)
    );
}

#[test]
fn test_strided_size_errors() {
    // stride < width * bpp
    assert_eq!(
        rgba_to_bgra_inplace_strided(&mut [0; 32], 2, 2, 4),
        Err(SizeError::InvalidStride)
    );
    // buffer too small
    assert_eq!(
        rgba_to_bgra_inplace_strided(&mut [0; 10], 2, 2, 8),
        Err(SizeError::InvalidStride)
    );
    // zero width
    assert_eq!(
        rgba_to_bgra_inplace_strided(&mut [0; 8], 0, 1, 8),
        Err(SizeError::InvalidStride)
    );
    // zero height
    assert_eq!(
        rgba_to_bgra_inplace_strided(&mut [0; 8], 2, 0, 8),
        Err(SizeError::InvalidStride)
    );
}

// -----------------------------------------------------------------------
// Alias correctness
// -----------------------------------------------------------------------

#[test]
fn test_aliases_match() {
    let data = make_4bpp(16);

    // bgra_to_rgba = rgba_to_bgra (symmetric)
    let mut a = data.clone();
    let mut b = data.clone();
    rgba_to_bgra_inplace(&mut a).unwrap();
    bgra_to_rgba_inplace(&mut b).unwrap();
    assert_eq!(a, b);

    // bgr_to_rgba = rgb_to_bgra
    let src3 = make_3bpp(16);
    let mut dst_a = vec![0u8; 64];
    let mut dst_b = vec![0u8; 64];
    bgr_to_rgba(&src3, &mut dst_a).unwrap();
    rgb_to_bgra(&src3, &mut dst_b).unwrap();
    assert_eq!(dst_a, dst_b);

    // bgr_to_bgra = rgb_to_rgba
    let mut dst_c = vec![0u8; 64];
    let mut dst_d = vec![0u8; 64];
    bgr_to_bgra(&src3, &mut dst_c).unwrap();
    rgb_to_rgba(&src3, &mut dst_d).unwrap();
    assert_eq!(dst_c, dst_d);

    // gray_to_bgra = gray_to_rgba
    let gray = make_1bpp(16);
    let mut dst_e = vec![0u8; 64];
    let mut dst_f = vec![0u8; 64];
    gray_to_bgra(&gray, &mut dst_e).unwrap();
    gray_to_rgba(&gray, &mut dst_f).unwrap();
    assert_eq!(dst_e, dst_f);

    // ARGB aliases
    // bgra_to_argb = argb_to_bgra (reverse is symmetric)
    let mut a2 = data.clone();
    let mut b2 = data.clone();
    argb_to_bgra_inplace(&mut a2).unwrap();
    bgra_to_argb_inplace(&mut b2).unwrap();
    assert_eq!(a2, b2, "argb_to_bgra = bgra_to_argb");

    // abgr_to_bgra = argb_to_rgba (same rotate left)
    let mut c2 = data.clone();
    let mut d2 = data.clone();
    argb_to_rgba_inplace(&mut c2).unwrap();
    abgr_to_bgra_inplace(&mut d2).unwrap();
    assert_eq!(c2, d2, "argb_to_rgba = abgr_to_bgra");

    // abgr_to_rgba = argb_to_bgra (same reverse)
    let mut e2 = data.clone();
    let mut f2 = data.clone();
    argb_to_bgra_inplace(&mut e2).unwrap();
    abgr_to_rgba_inplace(&mut f2).unwrap();
    assert_eq!(e2, f2, "argb_to_bgra = abgr_to_rgba");

    // rgba_to_abgr = argb_to_bgra (same reverse)
    let mut g2 = data.clone();
    let mut h2 = data.clone();
    argb_to_bgra_inplace(&mut g2).unwrap();
    rgba_to_abgr_inplace(&mut h2).unwrap();
    assert_eq!(g2, h2, "argb_to_bgra = rgba_to_abgr");

    // bgr_to_argb = rgb_to_abgr
    let mut dst_g = vec![0u8; 64];
    let mut dst_h = vec![0u8; 64];
    bgr_to_argb(&src3, &mut dst_g).unwrap();
    rgb_to_abgr(&src3, &mut dst_h).unwrap();
    assert_eq!(dst_g, dst_h, "bgr_to_argb = rgb_to_abgr");

    // bgr_to_abgr = rgb_to_argb
    let mut dst_i = vec![0u8; 64];
    let mut dst_j = vec![0u8; 64];
    bgr_to_abgr(&src3, &mut dst_i).unwrap();
    rgb_to_argb(&src3, &mut dst_j).unwrap();
    assert_eq!(dst_i, dst_j, "bgr_to_abgr = rgb_to_argb");

    // abgr_to_bgr = argb_to_rgb
    let mut dst_k = vec![0u8; 48];
    let mut dst_l = vec![0u8; 48];
    abgr_to_bgr(&data, &mut dst_k).unwrap();
    argb_to_rgb(&data, &mut dst_l).unwrap();
    assert_eq!(dst_k, dst_l, "abgr_to_bgr = argb_to_rgb");

    // abgr_to_rgb = argb_to_bgr
    let mut dst_m = vec![0u8; 48];
    let mut dst_n = vec![0u8; 48];
    abgr_to_rgb(&data, &mut dst_m).unwrap();
    argb_to_bgr(&data, &mut dst_n).unwrap();
    assert_eq!(dst_m, dst_n, "abgr_to_rgb = argb_to_bgr");

    // gray_to_abgr = gray_to_argb
    let mut dst_o = vec![0u8; 64];
    let mut dst_p = vec![0u8; 64];
    gray_to_abgr(&gray, &mut dst_o).unwrap();
    gray_to_argb(&gray, &mut dst_p).unwrap();
    assert_eq!(dst_o, dst_p, "gray_to_abgr = gray_to_argb");

    // fill_alpha_xrgb = fill_alpha_argb = fill_alpha_abgr = fill_alpha_xbgr
    let mut fa1 = data.clone();
    let mut fa2 = data.clone();
    let mut fa3 = data.clone();
    let mut fa4 = data.clone();
    fill_alpha_argb(&mut fa1).unwrap();
    fill_alpha_xrgb(&mut fa2).unwrap();
    fill_alpha_abgr(&mut fa3).unwrap();
    fill_alpha_xbgr(&mut fa4).unwrap();
    assert_eq!(fa1, fa2, "fill_alpha_argb = fill_alpha_xrgb");
    assert_eq!(fa1, fa3, "fill_alpha_argb = fill_alpha_abgr");
    assert_eq!(fa1, fa4, "fill_alpha_argb = fill_alpha_xbgr");
}

mod premul_u8_tests {
    use super::*;

    /// Reference: exact div-by-255 via integer math.
    fn ref_premul(c: u8, a: u8) -> u8 {
        ((c as u32 * a as u32 + 127) / 255) as u8
    }

    #[test]
    fn premul_u8_known_values() {
        // Full alpha: no change
        let mut buf = vec![128, 64, 32, 255];
        premultiply_alpha_rgba_u8(&mut buf).unwrap();
        assert_eq!(buf, [128, 64, 32, 255]);

        // Zero alpha: all channels become 0
        let mut buf = vec![255, 128, 64, 0];
        premultiply_alpha_rgba_u8(&mut buf).unwrap();
        assert_eq!(buf, [0, 0, 0, 0]);

        // Half alpha
        let mut buf = vec![200, 100, 50, 128];
        premultiply_alpha_rgba_u8(&mut buf).unwrap();
        // 200*128/255 ≈ 100.4 → 100, 100*128/255 ≈ 50.2 → 50, 50*128/255 ≈ 25.1 → 25
        assert_eq!(buf[0], ref_premul(200, 128));
        assert_eq!(buf[1], ref_premul(100, 128));
        assert_eq!(buf[2], ref_premul(50, 128));
        assert_eq!(buf[3], 128);
    }

    #[test]
    fn premul_u8_copy_matches_inplace() {
        let src: Vec<u8> = (0..256).map(|i| (i % 251) as u8).collect();
        let mut inplace = src.clone();
        premultiply_alpha_rgba_u8(&mut inplace).unwrap();
        let mut copy_dst = vec![0u8; src.len()];
        premultiply_alpha_rgba_u8_copy(&src, &mut copy_dst).unwrap();
        assert_eq!(inplace, copy_dst);
    }

    #[test]
    fn premul_u8_exhaustive_channel() {
        // Test all (channel, alpha) pairs for a single channel
        for a in 0..=255u8 {
            for c in 0..=255u8 {
                let mut buf = [c, 0, 0, a];
                premultiply_alpha_rgba_u8(&mut buf).unwrap();
                let expected = ref_premul(c, a);
                assert_eq!(
                    buf[0], expected,
                    "premul({c}, {a}): got {}, expected {expected}",
                    buf[0]
                );
                // Alpha preserved
                assert_eq!(buf[3], a);
                // Result must be ≤ alpha (premul invariant)
                assert!(buf[0] <= a, "premul({c}, {a}) = {} > alpha {a}", buf[0]);
            }
        }
    }

    #[test]
    fn premul_u8_idempotent_at_extremes() {
        // Already premultiplied: premul again should not change if c <= a
        for a in 0..=255u8 {
            let mut buf = [a, a, a, a]; // max premul value
            premultiply_alpha_rgba_u8(&mut buf).unwrap();
            // premul(a, a) = a*a/255, which is ≤ a
            assert!(buf[0] <= a);
            assert_eq!(buf[3], a);
        }
    }

    #[test]
    fn premul_u8_aliases() {
        let mut a = vec![200u8, 100, 50, 128, 255, 0, 128, 64];
        let mut b = a.clone();
        let mut c = a.clone();
        premultiply_alpha_rgba_u8(&mut a).unwrap();
        premultiply_alpha_rgba_u8(&mut b).unwrap();
        premultiply_alpha_bgra_u8(&mut c).unwrap();
        assert_eq!(a, b);
        assert_eq!(a, c);
    }

    #[test]
    fn permutation_premul_u8() {
        let report = for_each_token_permutation(policy(), |perm| {
            for n in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
                let src = make_4bpp(n);

                // In-place
                let mut buf = src.clone();
                premultiply_alpha_rgba_u8(&mut buf).unwrap();
                for (i, (s, d)) in src
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(buf.as_chunks::<4>().0.iter())
                    .enumerate()
                {
                    let a = s[3];
                    assert_eq!(d[0], ref_premul(s[0], a), "n={n} i={i} R tier={perm}");
                    assert_eq!(d[1], ref_premul(s[1], a), "n={n} i={i} G tier={perm}");
                    assert_eq!(d[2], ref_premul(s[2], a), "n={n} i={i} B tier={perm}");
                    assert_eq!(d[3], a, "n={n} i={i} A tier={perm}");
                }

                // Copy
                let mut dst = vec![0u8; src.len()];
                premultiply_alpha_rgba_u8_copy(&src, &mut dst).unwrap();
                assert_eq!(dst, buf, "copy vs inplace n={n} tier={perm}");
            }
        });
        std::eprintln!("premul_u8: {report}");
    }

    #[test]
    fn premul_u8_size_errors() {
        assert_eq!(
            premultiply_alpha_rgba_u8(&mut [0; 3]),
            Err(SizeError::NotPixelAligned)
        );
        assert_eq!(
            premultiply_alpha_rgba_u8(&mut []),
            Err(SizeError::NotPixelAligned)
        );
        assert_eq!(
            premultiply_alpha_rgba_u8_copy(&[0; 8], &mut [0; 4]),
            Err(SizeError::PixelCountMismatch)
        );
    }

    // --- Unaligned u8 premultiply tests ---
    unaligned_inplace_tests! {
        unaligned_premultiply_alpha_rgba_u8: premultiply_alpha_rgba_u8, 4;
    }

    unaligned_copy_tests! {
        unaligned_premultiply_alpha_rgba_u8_copy: premultiply_alpha_rgba_u8_copy, 4, 4;
    }
}

#[cfg(feature = "experimental")]
mod packed_format_tests {
    use super::*;

    /// Encode a single RGB565 pixel as little-endian bytes.
    fn encode_rgb565(r5: u16, g6: u16, b5: u16) -> [u8; 2] {
        let v = (r5 << 11) | (g6 << 5) | b5;
        v.to_le_bytes()
    }

    /// Encode a single RGBA4444 pixel as little-endian bytes.
    fn encode_rgba4444(r4: u16, g4: u16, b4: u16, a4: u16) -> [u8; 2] {
        let v = (r4 << 12) | (g4 << 8) | (b4 << 4) | a4;
        v.to_le_bytes()
    }

    /// Expand 5-bit value to 8-bit using MSB replication.
    fn expand5(v: u8) -> u8 {
        (v << 3) | (v >> 2)
    }
    /// Expand 6-bit value to 8-bit using MSB replication.
    fn expand6(v: u8) -> u8 {
        (v << 2) | (v >> 4)
    }
    /// Expand 4-bit value to 8-bit using nibble duplication.
    fn expand4(v: u8) -> u8 {
        (v << 4) | v
    }

    /// Reference: RGB565 (LE) → RGBA.
    fn ref_rgb565_to_rgba(src: &[u8]) -> Vec<u8> {
        let n = src.len() / 2;
        let mut out = vec![0u8; n * 4];
        for (s, d) in src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<4>().0.iter_mut())
        {
            let v = u16::from_le_bytes([s[0], s[1]]);
            let r5 = ((v >> 11) & 0x1F) as u8;
            let g6 = ((v >> 5) & 0x3F) as u8;
            let b5 = (v & 0x1F) as u8;
            d[0] = expand5(r5);
            d[1] = expand6(g6);
            d[2] = expand5(b5);
            d[3] = 0xFF;
        }
        out
    }

    /// Reference: RGB565 (LE) → BGRA.
    fn ref_rgb565_to_bgra(src: &[u8]) -> Vec<u8> {
        let n = src.len() / 2;
        let mut out = vec![0u8; n * 4];
        for (s, d) in src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<4>().0.iter_mut())
        {
            let v = u16::from_le_bytes([s[0], s[1]]);
            let r5 = ((v >> 11) & 0x1F) as u8;
            let g6 = ((v >> 5) & 0x3F) as u8;
            let b5 = (v & 0x1F) as u8;
            d[0] = expand5(b5);
            d[1] = expand6(g6);
            d[2] = expand5(r5);
            d[3] = 0xFF;
        }
        out
    }

    /// Reference: RGBA4444 (LE) → RGBA.
    fn ref_rgba4444_to_rgba(src: &[u8]) -> Vec<u8> {
        let n = src.len() / 2;
        let mut out = vec![0u8; n * 4];
        for (s, d) in src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<4>().0.iter_mut())
        {
            let v = u16::from_le_bytes([s[0], s[1]]);
            d[0] = expand4(((v >> 12) & 0xF) as u8);
            d[1] = expand4(((v >> 8) & 0xF) as u8);
            d[2] = expand4(((v >> 4) & 0xF) as u8);
            d[3] = expand4((v & 0xF) as u8);
        }
        out
    }

    /// Reference: RGBA4444 (LE) → BGRA.
    fn ref_rgba4444_to_bgra(src: &[u8]) -> Vec<u8> {
        let n = src.len() / 2;
        let mut out = vec![0u8; n * 4];
        for (s, d) in src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<4>().0.iter_mut())
        {
            let v = u16::from_le_bytes([s[0], s[1]]);
            d[0] = expand4(((v >> 4) & 0xF) as u8); // B
            d[1] = expand4(((v >> 8) & 0xF) as u8); // G
            d[2] = expand4(((v >> 12) & 0xF) as u8); // R
            d[3] = expand4((v & 0xF) as u8); // A
        }
        out
    }

    #[test]
    fn rgb565_known_values() {
        // All zeros → black, alpha 255
        let src = encode_rgb565(0, 0, 0);
        let mut dst = [0u8; 4];
        rgb565_to_rgba(&src, &mut dst).unwrap();
        assert_eq!(dst, [0, 0, 0, 255]);

        // All ones → white, alpha 255
        let src = encode_rgb565(31, 63, 31);
        rgb565_to_rgba(&src, &mut dst).unwrap();
        assert_eq!(dst, [255, 255, 255, 255]);

        // Pure red (5-bit max)
        let src = encode_rgb565(31, 0, 0);
        rgb565_to_rgba(&src, &mut dst).unwrap();
        assert_eq!(dst, [255, 0, 0, 255]);

        // Pure green (6-bit max)
        let src = encode_rgb565(0, 63, 0);
        rgb565_to_rgba(&src, &mut dst).unwrap();
        assert_eq!(dst, [0, 255, 0, 255]);

        // Pure blue (5-bit max)
        let src = encode_rgb565(0, 0, 31);
        rgb565_to_rgba(&src, &mut dst).unwrap();
        assert_eq!(dst, [0, 0, 255, 255]);

        // Mid-range: R=16, G=32, B=16
        let src = encode_rgb565(16, 32, 16);
        rgb565_to_rgba(&src, &mut dst).unwrap();
        assert_eq!(dst, [expand5(16), expand6(32), expand5(16), 255]);
    }

    #[test]
    fn rgba4444_known_values() {
        // All zeros
        let src = encode_rgba4444(0, 0, 0, 0);
        let mut dst = [0u8; 4];
        rgba4444_to_rgba(&src, &mut dst).unwrap();
        assert_eq!(dst, [0, 0, 0, 0]);

        // All max
        let src = encode_rgba4444(15, 15, 15, 15);
        rgba4444_to_rgba(&src, &mut dst).unwrap();
        assert_eq!(dst, [255, 255, 255, 255]);

        // Pure red, full alpha
        let src = encode_rgba4444(15, 0, 0, 15);
        rgba4444_to_rgba(&src, &mut dst).unwrap();
        assert_eq!(dst, [255, 0, 0, 255]);

        // Half alpha
        let src = encode_rgba4444(8, 4, 2, 7);
        rgba4444_to_rgba(&src, &mut dst).unwrap();
        assert_eq!(dst, [expand4(8), expand4(4), expand4(2), expand4(7)]);
    }

    #[test]
    fn rgb565_bgra_known_values() {
        // White → BGRA [255, 255, 255, 255]
        let src = encode_rgb565(31, 63, 31);
        let mut dst = [0u8; 4];
        rgb565_to_bgra(&src, &mut dst).unwrap();
        assert_eq!(dst, [255, 255, 255, 255]);

        // Pure red → BGRA [0, 0, 255, 255]
        let src = encode_rgb565(31, 0, 0);
        rgb565_to_bgra(&src, &mut dst).unwrap();
        assert_eq!(dst, [0, 0, 255, 255]);
    }

    #[test]
    fn permutation_rgb565_to_rgba() {
        let report = for_each_token_permutation(policy(), |perm| {
            for n in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
                let src = make_2bpp(n);
                let expected = ref_rgb565_to_rgba(&src);
                let mut dst = vec![0u8; n * 4];
                rgb565_to_rgba(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "rgb565_to_rgba n={n} tier={perm}");
            }
        });
        std::eprintln!("rgb565_to_rgba: {report}");
    }

    #[test]
    fn permutation_rgb565_to_bgra() {
        let report = for_each_token_permutation(policy(), |perm| {
            for n in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
                let src = make_2bpp(n);
                let expected = ref_rgb565_to_bgra(&src);
                let mut dst = vec![0u8; n * 4];
                rgb565_to_bgra(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "rgb565_to_bgra n={n} tier={perm}");
            }
        });
        std::eprintln!("rgb565_to_bgra: {report}");
    }

    #[test]
    fn permutation_rgba4444_to_rgba() {
        let report = for_each_token_permutation(policy(), |perm| {
            for n in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
                let src = make_2bpp(n);
                let expected = ref_rgba4444_to_rgba(&src);
                let mut dst = vec![0u8; n * 4];
                rgba4444_to_rgba(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "rgba4444_to_rgba n={n} tier={perm}");
            }
        });
        std::eprintln!("rgba4444_to_rgba: {report}");
    }

    #[test]
    fn permutation_rgba4444_to_bgra() {
        let report = for_each_token_permutation(policy(), |perm| {
            for n in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
                let src = make_2bpp(n);
                let expected = ref_rgba4444_to_bgra(&src);
                let mut dst = vec![0u8; n * 4];
                rgba4444_to_bgra(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "rgba4444_to_bgra n={n} tier={perm}");
            }
        });
        std::eprintln!("rgba4444_to_bgra: {report}");
    }

    #[test]
    fn packed_size_errors() {
        // Empty source
        assert_eq!(
            rgb565_to_rgba(&[], &mut [0; 4]),
            Err(SizeError::NotPixelAligned)
        );
        // Odd byte count (not pixel-aligned)
        assert_eq!(
            rgb565_to_rgba(&[0; 3], &mut [0; 8]),
            Err(SizeError::NotPixelAligned)
        );
        // Dst too small
        assert_eq!(
            rgb565_to_rgba(&[0; 4], &mut [0; 4]),
            Err(SizeError::PixelCountMismatch)
        );
        // Same for RGBA4444
        assert_eq!(
            rgba4444_to_rgba(&[0; 1], &mut [0; 4]),
            Err(SizeError::NotPixelAligned)
        );
        assert_eq!(
            rgba4444_to_rgba(&[0; 4], &mut [0; 4]),
            Err(SizeError::PixelCountMismatch)
        );
    }

    #[test]
    fn packed_strided_basic() {
        // 2×2 image with stride > width
        let w = 2;
        let h = 2;
        let src_stride = w * 2 + 4; // 4 bytes padding per row
        let dst_stride = w * 4 + 8; // 8 bytes padding per row

        // Build source: 2 pixels per row + padding
        let mut src = vec![0u8; (h - 1) * src_stride + w * 2];
        // Row 0: two known pixels
        src[0..2].copy_from_slice(&encode_rgb565(31, 0, 0)); // red
        src[2..4].copy_from_slice(&encode_rgb565(0, 63, 0)); // green
        // Row 1: two known pixels
        src[src_stride..src_stride + 2].copy_from_slice(&encode_rgb565(0, 0, 31)); // blue
        src[src_stride + 2..src_stride + 4].copy_from_slice(&encode_rgb565(31, 63, 31)); // white

        let mut dst = vec![0u8; (h - 1) * dst_stride + w * 4];
        rgb565_to_rgba_strided(&src, &mut dst, w, h, src_stride, dst_stride).unwrap();

        // Check row 0
        assert_eq!(&dst[0..4], &[255, 0, 0, 255]); // red
        assert_eq!(&dst[4..8], &[0, 255, 0, 255]); // green
        // Check row 1
        assert_eq!(&dst[dst_stride..dst_stride + 4], &[0, 0, 255, 255]); // blue
        assert_eq!(&dst[dst_stride + 4..dst_stride + 8], &[255, 255, 255, 255]); // white
    }

    #[test]
    fn rgb565_expansion_boundaries() {
        // Verify every 5-bit value expands correctly (0→0, 31→255)
        for v in 0..32u16 {
            let src = encode_rgb565(v, 0, 0);
            let mut dst = [0u8; 4];
            rgb565_to_rgba(&src, &mut dst).unwrap();
            let expected = ((v << 3) | (v >> 2)) as u8;
            assert_eq!(dst[0], expected, "5-bit expand({v})");
        }
        // Verify every 6-bit value expands correctly (0→0, 63→255)
        for v in 0..64u16 {
            let src = encode_rgb565(0, v, 0);
            let mut dst = [0u8; 4];
            rgb565_to_rgba(&src, &mut dst).unwrap();
            let expected = ((v << 2) | (v >> 4)) as u8;
            assert_eq!(dst[1], expected, "6-bit expand({v})");
        }
    }

    #[test]
    fn rgba4444_expansion_boundaries() {
        // Verify every 4-bit value expands correctly (0→0, 15→255)
        for v in 0..16u16 {
            let src = encode_rgba4444(v, 0, 0, 0);
            let mut dst = [0u8; 4];
            rgba4444_to_rgba(&src, &mut dst).unwrap();
            let expected = ((v << 4) | v) as u8;
            assert_eq!(dst[0], expected, "4-bit expand({v})");
        }
    }

    #[test]
    fn rgb565_to_rgba_exhaustive() {
        // Test ALL 65536 possible RGB565 values
        let mut src = vec![0u8; 65536 * 2];
        for i in 0u32..65536 {
            let le = (i as u16).to_le_bytes();
            src[i as usize * 2] = le[0];
            src[i as usize * 2 + 1] = le[1];
        }
        let mut dst = vec![0u8; 65536 * 4];
        rgb565_to_rgba(&src, &mut dst).unwrap();
        for i in 0u32..65536 {
            let v = i as u16;
            let r5 = ((v >> 11) & 0x1F) as u8;
            let g6 = ((v >> 5) & 0x3F) as u8;
            let b5 = (v & 0x1F) as u8;
            let expected = [expand5(r5), expand6(g6), expand5(b5), 255];
            let got = &dst[i as usize * 4..i as usize * 4 + 4];
            assert_eq!(got, &expected, "RGB565→RGBA mismatch at 0x{i:04X}");
        }
    }

    #[test]
    fn rgb565_to_bgra_exhaustive() {
        let mut src = vec![0u8; 65536 * 2];
        for i in 0u32..65536 {
            let le = (i as u16).to_le_bytes();
            src[i as usize * 2] = le[0];
            src[i as usize * 2 + 1] = le[1];
        }
        let mut dst = vec![0u8; 65536 * 4];
        rgb565_to_bgra(&src, &mut dst).unwrap();
        for i in 0u32..65536 {
            let v = i as u16;
            let r5 = ((v >> 11) & 0x1F) as u8;
            let g6 = ((v >> 5) & 0x3F) as u8;
            let b5 = (v & 0x1F) as u8;
            let expected = [expand5(b5), expand6(g6), expand5(r5), 255];
            let got = &dst[i as usize * 4..i as usize * 4 + 4];
            assert_eq!(got, &expected, "RGB565→BGRA mismatch at 0x{i:04X}");
        }
    }

    #[test]
    fn rgba4444_to_rgba_exhaustive() {
        let mut src = vec![0u8; 65536 * 2];
        for i in 0u32..65536 {
            let le = (i as u16).to_le_bytes();
            src[i as usize * 2] = le[0];
            src[i as usize * 2 + 1] = le[1];
        }
        let mut dst = vec![0u8; 65536 * 4];
        rgba4444_to_rgba(&src, &mut dst).unwrap();
        for i in 0u32..65536 {
            let v = i as u16;
            let r4 = ((v >> 12) & 0xF) as u8;
            let g4 = ((v >> 8) & 0xF) as u8;
            let b4 = ((v >> 4) & 0xF) as u8;
            let a4 = (v & 0xF) as u8;
            let expected = [expand4(r4), expand4(g4), expand4(b4), expand4(a4)];
            let got = &dst[i as usize * 4..i as usize * 4 + 4];
            assert_eq!(got, &expected, "RGBA4444→RGBA mismatch at 0x{i:04X}");
        }
    }

    #[test]
    fn rgba4444_to_bgra_exhaustive() {
        let mut src = vec![0u8; 65536 * 2];
        for i in 0u32..65536 {
            let le = (i as u16).to_le_bytes();
            src[i as usize * 2] = le[0];
            src[i as usize * 2 + 1] = le[1];
        }
        let mut dst = vec![0u8; 65536 * 4];
        rgba4444_to_bgra(&src, &mut dst).unwrap();
        for i in 0u32..65536 {
            let v = i as u16;
            let r4 = ((v >> 12) & 0xF) as u8;
            let g4 = ((v >> 8) & 0xF) as u8;
            let b4 = ((v >> 4) & 0xF) as u8;
            let a4 = (v & 0xF) as u8;
            let expected = [expand4(b4), expand4(g4), expand4(r4), expand4(a4)];
            let got = &dst[i as usize * 4..i as usize * 4 + 4];
            assert_eq!(got, &expected, "RGBA4444→BGRA mismatch at 0x{i:04X}");
        }
    }

    #[test]
    fn strided_padding_untouched() {
        for w in [1, 3, 7, 16, 31, 64] {
            let h = 4;
            let src_stride = w * 2 + 6;
            let dst_stride = w * 4 + 12;
            let src_total = (h - 1) * src_stride + w * 2;
            let dst_total = (h - 1) * dst_stride + w * 4;
            let mut src = vec![0xDDu8; src_total];
            for y in 0..h {
                for x in 0..w * 2 {
                    src[y * src_stride + x] = ((y * w * 2 + x) % 251) as u8;
                }
            }
            let mut dst = vec![0xEEu8; dst_total];
            rgb565_to_rgba_strided(&src, &mut dst, w, h, src_stride, dst_stride).unwrap();

            // Per-row output must match contiguous
            for y in 0..h {
                let row_src = &src[y * src_stride..y * src_stride + w * 2];
                let mut expected = vec![0u8; w * 4];
                rgb565_to_rgba(row_src, &mut expected).unwrap();
                let got = &dst[y * dst_stride..y * dst_stride + w * 4];
                assert_eq!(got, &expected[..], "strided mismatch w={w} row={y}");
            }

            // Padding bytes must be untouched
            for y in 0..h - 1 {
                let pad = &dst[y * dst_stride + w * 4..(y + 1) * dst_stride];
                for (j, &b) in pad.iter().enumerate() {
                    assert_eq!(b, 0xEE, "padding overwritten w={w} y={y} offset={j}");
                }
            }
        }
    }

    // === Compress direction tests ===

    /// Reference: compress 8-bit to 5-bit with round-to-nearest.
    fn compress5(v: u8) -> u8 {
        (f64::from(v) * 31.0 / 255.0).round() as u8
    }
    fn compress6(v: u8) -> u8 {
        (f64::from(v) * 63.0 / 255.0).round() as u8
    }
    fn compress4(v: u8) -> u8 {
        (f64::from(v) * 15.0 / 255.0).round() as u8
    }

    /// Reference: RGBA → RGB565 (LE).
    fn ref_rgba_to_rgb565(src: &[u8]) -> Vec<u8> {
        let n = src.len() / 4;
        let mut out = vec![0u8; n * 2];
        for (s, d) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0.iter_mut())
        {
            let r5 = compress5(s[0]) as u16;
            let g6 = compress6(s[1]) as u16;
            let b5 = compress5(s[2]) as u16;
            d.copy_from_slice(&((r5 << 11) | (g6 << 5) | b5).to_le_bytes());
        }
        out
    }

    /// Reference: BGRA → RGB565 (LE).
    fn ref_bgra_to_rgb565(src: &[u8]) -> Vec<u8> {
        let n = src.len() / 4;
        let mut out = vec![0u8; n * 2];
        for (s, d) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0.iter_mut())
        {
            let r5 = compress5(s[2]) as u16;
            let g6 = compress6(s[1]) as u16;
            let b5 = compress5(s[0]) as u16;
            d.copy_from_slice(&((r5 << 11) | (g6 << 5) | b5).to_le_bytes());
        }
        out
    }

    /// Reference: RGBA → RGBA4444 (LE).
    fn ref_rgba_to_rgba4444(src: &[u8]) -> Vec<u8> {
        let n = src.len() / 4;
        let mut out = vec![0u8; n * 2];
        for (s, d) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0.iter_mut())
        {
            let r4 = compress4(s[0]) as u16;
            let g4 = compress4(s[1]) as u16;
            let b4 = compress4(s[2]) as u16;
            let a4 = compress4(s[3]) as u16;
            d.copy_from_slice(&((r4 << 12) | (g4 << 8) | (b4 << 4) | a4).to_le_bytes());
        }
        out
    }

    /// Reference: BGRA → RGBA4444 (LE).
    fn ref_bgra_to_rgba4444(src: &[u8]) -> Vec<u8> {
        let n = src.len() / 4;
        let mut out = vec![0u8; n * 2];
        for (s, d) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(out.as_chunks_mut::<2>().0.iter_mut())
        {
            let r4 = compress4(s[2]) as u16;
            let g4 = compress4(s[1]) as u16;
            let b4 = compress4(s[0]) as u16;
            let a4 = compress4(s[3]) as u16;
            d.copy_from_slice(&((r4 << 12) | (g4 << 8) | (b4 << 4) | a4).to_le_bytes());
        }
        out
    }

    #[test]
    fn rgba_to_rgb565_known_values() {
        let mut dst = [0u8; 2];
        // Black
        rgba_to_rgb565(&[0, 0, 0, 255], &mut dst).unwrap();
        assert_eq!(u16::from_le_bytes(dst), 0);
        // White
        rgba_to_rgb565(&[255, 255, 255, 255], &mut dst).unwrap();
        assert_eq!(u16::from_le_bytes(dst), 0xFFFF);
        // Pure red
        rgba_to_rgb565(&[255, 0, 0, 255], &mut dst).unwrap();
        assert_eq!(u16::from_le_bytes(dst), 0xF800);
        // Pure green
        rgba_to_rgb565(&[0, 255, 0, 255], &mut dst).unwrap();
        assert_eq!(u16::from_le_bytes(dst), 0x07E0);
        // Pure blue
        rgba_to_rgb565(&[0, 0, 255, 255], &mut dst).unwrap();
        assert_eq!(u16::from_le_bytes(dst), 0x001F);
        // Alpha is ignored
        rgba_to_rgb565(&[255, 255, 255, 0], &mut dst).unwrap();
        assert_eq!(u16::from_le_bytes(dst), 0xFFFF);
    }

    #[test]
    fn rgba_to_rgba4444_known_values() {
        let mut dst = [0u8; 2];
        // Black transparent
        rgba_to_rgba4444(&[0, 0, 0, 0], &mut dst).unwrap();
        assert_eq!(u16::from_le_bytes(dst), 0);
        // White opaque
        rgba_to_rgba4444(&[255, 255, 255, 255], &mut dst).unwrap();
        assert_eq!(u16::from_le_bytes(dst), 0xFFFF);
        // Red opaque
        rgba_to_rgba4444(&[255, 0, 0, 255], &mut dst).unwrap();
        assert_eq!(u16::from_le_bytes(dst), 0xF00F);
    }

    #[test]
    fn rgb565_roundtrip_exhaustive() {
        // expand(compress(expand(x))) == expand(x) for all x in [0..32/64/32]
        // Build all 65536 packed values, expand, compress, expand again
        let mut packed = vec![0u8; 65536 * 2];
        for i in 0u32..65536 {
            packed[i as usize * 2..][..2].copy_from_slice(&(i as u16).to_le_bytes());
        }
        let mut expanded = vec![0u8; 65536 * 4];
        rgb565_to_rgba(&packed, &mut expanded).unwrap();

        let mut recompressed = vec![0u8; 65536 * 2];
        rgba_to_rgb565(&expanded, &mut recompressed).unwrap();

        let mut re_expanded = vec![0u8; 65536 * 4];
        rgb565_to_rgba(&recompressed, &mut re_expanded).unwrap();

        assert_eq!(expanded, re_expanded, "RGB565 roundtrip failed");
    }

    #[test]
    fn rgba4444_roundtrip_exhaustive() {
        let mut packed = vec![0u8; 65536 * 2];
        for i in 0u32..65536 {
            packed[i as usize * 2..][..2].copy_from_slice(&(i as u16).to_le_bytes());
        }
        let mut expanded = vec![0u8; 65536 * 4];
        rgba4444_to_rgba(&packed, &mut expanded).unwrap();

        let mut recompressed = vec![0u8; 65536 * 2];
        rgba_to_rgba4444(&expanded, &mut recompressed).unwrap();

        let mut re_expanded = vec![0u8; 65536 * 4];
        rgba4444_to_rgba(&recompressed, &mut re_expanded).unwrap();

        assert_eq!(expanded, re_expanded, "RGBA4444 roundtrip failed");
    }

    #[test]
    fn compress_endpoints() {
        // 0→0, 255→max for all bit depths
        assert_eq!(compress5(0), 0);
        assert_eq!(compress5(255), 31);
        assert_eq!(compress6(0), 0);
        assert_eq!(compress6(255), 63);
        assert_eq!(compress4(0), 0);
        assert_eq!(compress4(255), 15);
    }

    #[test]
    fn permutation_rgba_to_rgb565() {
        let report = for_each_token_permutation(policy(), |perm| {
            for n in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
                let src = make_4bpp(n);
                let expected = ref_rgba_to_rgb565(&src);
                let mut dst = vec![0u8; n * 2];
                rgba_to_rgb565(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "rgba_to_rgb565 n={n} tier={perm}");
            }
        });
        std::eprintln!("rgba_to_rgb565: {report}");
    }

    #[test]
    fn permutation_bgra_to_rgb565() {
        let report = for_each_token_permutation(policy(), |perm| {
            for n in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
                let src = make_4bpp(n);
                let expected = ref_bgra_to_rgb565(&src);
                let mut dst = vec![0u8; n * 2];
                bgra_to_rgb565(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "bgra_to_rgb565 n={n} tier={perm}");
            }
        });
        std::eprintln!("bgra_to_rgb565: {report}");
    }

    #[test]
    fn permutation_rgba_to_rgba4444() {
        let report = for_each_token_permutation(policy(), |perm| {
            for n in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
                let src = make_4bpp(n);
                let expected = ref_rgba_to_rgba4444(&src);
                let mut dst = vec![0u8; n * 2];
                rgba_to_rgba4444(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "rgba_to_rgba4444 n={n} tier={perm}");
            }
        });
        std::eprintln!("rgba_to_rgba4444: {report}");
    }

    #[test]
    fn permutation_bgra_to_rgba4444() {
        let report = for_each_token_permutation(policy(), |perm| {
            for n in [1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64] {
                let src = make_4bpp(n);
                let expected = ref_bgra_to_rgba4444(&src);
                let mut dst = vec![0u8; n * 2];
                bgra_to_rgba4444(&src, &mut dst).unwrap();
                assert_eq!(dst, expected, "bgra_to_rgba4444 n={n} tier={perm}");
            }
        });
        std::eprintln!("bgra_to_rgba4444: {report}");
    }

    #[test]
    fn compress_size_errors() {
        // Empty
        assert_eq!(
            rgba_to_rgb565(&[], &mut [0; 2]),
            Err(SizeError::NotPixelAligned)
        );
        // Not 4-byte aligned
        assert_eq!(
            rgba_to_rgb565(&[0; 3], &mut [0; 2]),
            Err(SizeError::NotPixelAligned)
        );
        // Dst too small
        assert_eq!(
            rgba_to_rgb565(&[0; 8], &mut [0; 2]),
            Err(SizeError::PixelCountMismatch)
        );
        // Same for RGBA4444
        assert_eq!(
            rgba_to_rgba4444(&[0; 5], &mut [0; 2]),
            Err(SizeError::NotPixelAligned)
        );
        assert_eq!(
            rgba_to_rgba4444(&[0; 8], &mut [0; 2]),
            Err(SizeError::PixelCountMismatch)
        );
    }

    #[test]
    fn compress_bgra_matches_swapped_rgba() {
        // BGRA→RGB565 should give same result as swapping R/B then RGBA→RGB565
        let bgra = make_4bpp(64);
        let mut rgba = bgra.clone();
        for px in rgba.as_chunks_mut::<4>().0.iter_mut() {
            px.swap(0, 2);
        }
        let mut dst_from_bgra = vec![0u8; 64 * 2];
        let mut dst_from_rgba = vec![0u8; 64 * 2];
        bgra_to_rgb565(&bgra, &mut dst_from_bgra).unwrap();
        rgba_to_rgb565(&rgba, &mut dst_from_rgba).unwrap();
        assert_eq!(dst_from_bgra, dst_from_rgba);
    }

    // --- Unaligned packed format tests ---
    // Expand: 2bpp → 4bpp
    unaligned_copy_tests! {
        unaligned_rgb565_to_rgba: rgb565_to_rgba, 2, 4;
        unaligned_rgb565_to_bgra: rgb565_to_bgra, 2, 4;
        unaligned_rgba4444_to_rgba: rgba4444_to_rgba, 2, 4;
        unaligned_rgba4444_to_bgra: rgba4444_to_bgra, 2, 4;
        unaligned_rgba_to_rgb565: rgba_to_rgb565, 4, 2;
        unaligned_bgra_to_rgb565: bgra_to_rgb565, 4, 2;
        unaligned_rgba_to_rgba4444: rgba_to_rgba4444, 4, 2;
        unaligned_bgra_to_rgba4444: bgra_to_rgba4444, 4, 2;
    }
}

/// Exhaustive table-driven verification of all 168 default-feature `garb::bytes`
/// functions across every active SIMD tier, with high-contrast inputs,
/// misaligned buffer offsets, oversized destinations (slack), padded strides,
/// and canary guard bytes before/after every destination.
#[test]
fn permutation_all_168_bytes_functions() {
    type StridedCopyFn = fn(&[u8], &mut [u8], usize, usize, usize, usize) -> Result<(), SizeError>;
    type StridedInplaceFn = fn(&mut [u8], usize, usize, usize) -> Result<(), SizeError>;

    #[derive(Clone, Copy)]
    enum FnKind {
        Copy(fn(&[u8], &mut [u8]) -> Result<(), SizeError>),
        Inplace(fn(&mut [u8]) -> Result<(), SizeError>),
        StridedCopy(StridedCopyFn),
        StridedInplace(StridedInplaceFn),
    }

    struct Entry {
        name: &'static str,
        func: FnKind,
    }

    macro_rules! entry {
        (C $n:ident) => {
            Entry {
                name: stringify!($n),
                func: FnKind::Copy($n),
            }
        };
        (I $n:ident) => {
            Entry {
                name: stringify!($n),
                func: FnKind::Inplace($n),
            }
        };
        (SC $n:ident) => {
            Entry {
                name: stringify!($n),
                func: FnKind::StridedCopy($n),
            }
        };
        (SI $n:ident) => {
            Entry {
                name: stringify!($n),
                func: FnKind::StridedInplace($n),
            }
        };
    }

    static TABLE: &[Entry] = &[
        entry!(I rgba_to_bgra_inplace),
        entry!(C rgba_to_bgra),
        entry!(I fill_alpha_rgba),
        entry!(I fill_alpha_bgra),
        entry!(C rgb_to_bgra),
        entry!(C rgb_to_rgba),
        entry!(C gray_to_rgba),
        entry!(C gray_alpha_to_rgba),
        entry!(SI rgba_to_bgra_inplace_strided),
        entry!(SC rgba_to_bgra_strided),
        entry!(SI fill_alpha_rgba_strided),
        entry!(SI fill_alpha_bgra_strided),
        entry!(SC rgb_to_bgra_strided),
        entry!(SC rgb_to_rgba_strided),
        entry!(SC gray_to_rgba_strided),
        entry!(SC gray_alpha_to_rgba_strided),
        entry!(I rgb_to_bgr_inplace),
        entry!(C rgb_to_bgr),
        entry!(C rgba_to_rgb),
        entry!(C bgra_to_rgb),
        entry!(SI rgb_to_bgr_inplace_strided),
        entry!(SC rgb_to_bgr_strided),
        entry!(SC rgba_to_rgb_strided),
        entry!(SC bgra_to_rgb_strided),
        entry!(I argb_to_rgba_inplace),
        entry!(C argb_to_rgba),
        entry!(I rgba_to_argb_inplace),
        entry!(C rgba_to_argb),
        entry!(I argb_to_bgra_inplace),
        entry!(C argb_to_bgra),
        entry!(I fill_alpha_argb),
        entry!(I fill_alpha_xrgb),
        entry!(C rgb_to_argb),
        entry!(C rgb_to_abgr),
        entry!(C argb_to_rgb),
        entry!(C argb_to_bgr),
        entry!(C gray_to_argb),
        entry!(C gray_alpha_to_argb),
        entry!(SI argb_to_rgba_inplace_strided),
        entry!(SC argb_to_rgba_strided),
        entry!(SI rgba_to_argb_inplace_strided),
        entry!(SC rgba_to_argb_strided),
        entry!(SI argb_to_bgra_inplace_strided),
        entry!(SC argb_to_bgra_strided),
        entry!(SI fill_alpha_argb_strided),
        entry!(SI fill_alpha_xrgb_strided),
        entry!(SC rgb_to_argb_strided),
        entry!(SC rgb_to_abgr_strided),
        entry!(SC argb_to_rgb_strided),
        entry!(SC argb_to_bgr_strided),
        entry!(SC gray_to_argb_strided),
        entry!(SC gray_alpha_to_argb_strided),
        entry!(I bgra_to_rgba_inplace),
        entry!(C bgra_to_rgba),
        entry!(I bgr_to_rgb_inplace),
        entry!(C bgr_to_rgb),
        entry!(C bgr_to_rgba),
        entry!(C bgr_to_bgra),
        entry!(C gray_to_bgra),
        entry!(C gray_alpha_to_bgra),
        entry!(C bgra_to_bgr),
        entry!(C rgba_to_bgr),
        entry!(SI bgra_to_rgba_inplace_strided),
        entry!(SC bgra_to_rgba_strided),
        entry!(SC bgr_to_rgba_strided),
        entry!(SC bgr_to_bgra_strided),
        entry!(SC gray_to_bgra_strided),
        entry!(SC gray_alpha_to_bgra_strided),
        entry!(SC bgra_to_bgr_strided),
        entry!(SC rgba_to_bgr_strided),
        entry!(SI bgr_to_rgb_inplace_strided),
        entry!(SC bgr_to_rgb_strided),
        entry!(I abgr_to_bgra_inplace),
        entry!(C abgr_to_bgra),
        entry!(I bgra_to_abgr_inplace),
        entry!(C bgra_to_abgr),
        entry!(I bgra_to_argb_inplace),
        entry!(C bgra_to_argb),
        entry!(I abgr_to_rgba_inplace),
        entry!(C abgr_to_rgba),
        entry!(I rgba_to_abgr_inplace),
        entry!(C rgba_to_abgr),
        entry!(I fill_alpha_abgr),
        entry!(I fill_alpha_xbgr),
        entry!(C bgr_to_argb),
        entry!(C bgr_to_abgr),
        entry!(C abgr_to_bgr),
        entry!(C abgr_to_rgb),
        entry!(C gray_to_abgr),
        entry!(C gray_alpha_to_abgr),
        entry!(SI abgr_to_bgra_inplace_strided),
        entry!(SC abgr_to_bgra_strided),
        entry!(SI bgra_to_abgr_inplace_strided),
        entry!(SC bgra_to_abgr_strided),
        entry!(SI bgra_to_argb_inplace_strided),
        entry!(SC bgra_to_argb_strided),
        entry!(SI abgr_to_rgba_inplace_strided),
        entry!(SC abgr_to_rgba_strided),
        entry!(SI rgba_to_abgr_inplace_strided),
        entry!(SC rgba_to_abgr_strided),
        entry!(SI fill_alpha_abgr_strided),
        entry!(SI fill_alpha_xbgr_strided),
        entry!(SC bgr_to_argb_strided),
        entry!(SC bgr_to_abgr_strided),
        entry!(SC abgr_to_bgr_strided),
        entry!(SC abgr_to_rgb_strided),
        entry!(SC gray_to_abgr_strided),
        entry!(SC gray_alpha_to_abgr_strided),
        entry!(C rgb_to_gray),
        entry!(C bgr_to_gray),
        entry!(C rgba_to_gray),
        entry!(C bgra_to_gray),
        entry!(C convert_u8_to_u16),
        entry!(C convert_u16_to_u8),
        entry!(C gray_to_rgb),
        entry!(C gray_alpha_to_rgb),
        entry!(C gray_to_gray_alpha),
        entry!(C gray_alpha_to_gray),
        entry!(C rgb_to_gray_identity),
        entry!(C rgba_to_gray_identity),
        entry!(C gray_to_bgr),
        entry!(C gray_alpha_to_bgr),
        entry!(C bgr_to_gray_identity),
        entry!(C bgra_to_gray_identity),
        entry!(SC gray_to_rgb_strided),
        entry!(SC gray_alpha_to_rgb_strided),
        entry!(SC gray_to_gray_alpha_strided),
        entry!(SC gray_alpha_to_gray_strided),
        entry!(SC rgb_to_gray_identity_strided),
        entry!(SC rgba_to_gray_identity_strided),
        entry!(SC gray_to_bgr_strided),
        entry!(SC gray_alpha_to_bgr_strided),
        entry!(SC bgr_to_gray_identity_strided),
        entry!(SC bgra_to_gray_identity_strided),
        entry!(SC convert_u8_to_u16_strided),
        entry!(SC convert_u16_to_u8_strided),
        entry!(I premultiply_alpha_rgba_u8),
        entry!(I premultiply_alpha_bgra_u8),
        entry!(C premultiply_alpha_rgba_u8_copy),
        entry!(C premultiply_alpha_bgra_u8_copy),
        entry!(SI premultiply_alpha_rgba_u8_strided),
        entry!(SI premultiply_alpha_bgra_u8_strided),
        entry!(SC premultiply_alpha_rgba_u8_copy_strided),
        entry!(SC premultiply_alpha_bgra_u8_copy_strided),
        entry!(C rgb_to_gray_bt709),
        entry!(SC rgb_to_gray_bt709_strided),
        entry!(C bgr_to_gray_bt709),
        entry!(SC bgr_to_gray_bt709_strided),
        entry!(C rgba_to_gray_bt709),
        entry!(SC rgba_to_gray_bt709_strided),
        entry!(C bgra_to_gray_bt709),
        entry!(SC bgra_to_gray_bt709_strided),
        entry!(C rgb_to_gray_bt601),
        entry!(SC rgb_to_gray_bt601_strided),
        entry!(C bgr_to_gray_bt601),
        entry!(SC bgr_to_gray_bt601_strided),
        entry!(C rgba_to_gray_bt601),
        entry!(SC rgba_to_gray_bt601_strided),
        entry!(C bgra_to_gray_bt601),
        entry!(SC bgra_to_gray_bt601_strided),
        entry!(C rgb_to_gray_bt2020),
        entry!(SC rgb_to_gray_bt2020_strided),
        entry!(C bgr_to_gray_bt2020),
        entry!(SC bgr_to_gray_bt2020_strided),
        entry!(C rgba_to_gray_bt2020),
        entry!(SC rgba_to_gray_bt2020_strided),
        entry!(C bgra_to_gray_bt2020),
        entry!(SC bgra_to_gray_bt2020_strided),
    ];

    fn chans(fmt: &str) -> &'static [u8] {
        match fmt {
            "rgb" => b"RGB",
            "bgr" => b"BGR",
            "rgba" => b"RGBA",
            "bgra" => b"BGRA",
            "argb" | "xrgb" => b"ARGB",
            "abgr" | "xbgr" => b"ABGR",
            "gray" => b"Y",
            "gray_alpha" => b"YA",
            other => panic!("unknown format {other}"),
        }
    }

    #[derive(Clone, Copy)]
    enum RefOp {
        Map(&'static [u8], &'static [u8]),
        Luma(&'static [u8], [u32; 3]),
        Ident(usize),
        Fill(&'static [u8]),
        U8U16,
        U16U8,
        Premul,
    }

    fn parse_op(name: &str) -> RefOp {
        let n = name.strip_suffix("_strided").unwrap_or(name);
        let n = n.strip_suffix("_inplace").unwrap_or(n);
        if n == "convert_u8_to_u16" {
            return RefOp::U8U16;
        }
        if n == "convert_u16_to_u8" {
            return RefOp::U16U8;
        }
        if n.starts_with("premultiply") {
            return RefOp::Premul;
        }
        if let Some(f) = n.strip_prefix("fill_alpha_") {
            return RefOp::Fill(chans(f));
        }
        let i = n.find("_to_").expect("missing _to_");
        let (s, d) = (chans(&n[..i]), &n[i + 4..]);
        match d {
            "gray_identity" => RefOp::Ident(s.len()),
            "gray_bt709" => RefOp::Luma(s, [54, 183, 19]),
            "gray" if s.len() >= 3 => RefOp::Luma(s, [54, 183, 19]),
            "gray_bt601" => RefOp::Luma(s, [77, 150, 29]),
            "gray_bt2020" => RefOp::Luma(s, [67, 174, 15]),
            _ => RefOp::Map(s, chans(d)),
        }
    }

    impl RefOp {
        fn bpp(self) -> (usize, usize) {
            match self {
                Self::Map(s, d) => (s.len(), d.len()),
                Self::Luma(s, _) => (s.len(), 1),
                Self::Ident(n) => (n, 1),
                Self::Fill(_) | Self::Premul => (4, 4),
                Self::U8U16 => (1, 2),
                Self::U16U8 => (2, 1),
            }
        }

        fn apply(self, s: &[u8], d: &mut [u8]) {
            match self {
                Self::Map(sc, dc) => {
                    for (o, &c) in d.iter_mut().zip(dc) {
                        let find = |ch: u8| sc.iter().position(|&x| x == ch);
                        *o = match find(c).or_else(|| if c != b'A' { find(b'Y') } else { None }) {
                            Some(i) => s[i],
                            None => {
                                assert_eq!(c, b'A');
                                255
                            }
                        };
                    }
                }
                Self::Luma(sc, w) => {
                    let mut t = 128u32;
                    for (k, c) in b"RGB".iter().enumerate() {
                        t += w[k] * s[sc.iter().position(|x| x == c).unwrap()] as u32;
                    }
                    d[0] = (t >> 8) as u8;
                }
                Self::Ident(_) => d[0] = s[0],
                Self::Fill(sc) => {
                    for i in 0..4 {
                        d[i] = if sc[i] == b'A' { 255 } else { s[i] };
                    }
                }
                Self::U8U16 => d.copy_from_slice(&(s[0] as u16 * 257).to_ne_bytes()),
                Self::U16U8 => {
                    d[0] = ((u16::from_ne_bytes([s[0], s[1]]) as u32 + 128) / 257) as u8;
                }
                Self::Premul => {
                    for i in 0..3 {
                        d[i] = ((s[i] as u32 * s[3] as u32 * 2 + 255) / 510) as u8;
                    }
                    d[3] = s[3];
                }
            }
        }
    }

    const BUF_LEN: usize = 4096;
    let mut src_buf = vec![0u8; BUF_LEN];
    let mut work_buf = vec![0u8; BUF_LEN];
    let mut want_buf = vec![0u8; BUF_LEN];
    let mut got_buf = vec![0u8; BUF_LEN];

    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut fill_bytes = |buf: &mut [u8], mode: usize| {
        for x in buf {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let r = (seed >> 24) as u8;
            *x = match mode {
                0 => r,
                1 if r & 1 == 0 => 0,
                _ => 255,
            };
        }
    };

    let widths_contig: &[usize] = &[
        1, 2, 3, 4, 5, 7, 8, 9, 11, 15, 16, 17, 19, 23, 24, 31, 32, 33, 35, 47, 48, 49, 63, 64, 65,
        67, 70, 73, 127, 128, 129,
    ];
    let widths_strided: &[usize] = &[
        1, 2, 3, 4, 7, 8, 15, 16, 17, 19, 31, 32, 33, 48, 63, 64, 65, 70,
    ];

    let report = for_each_token_permutation(policy(), |perm| {
        for e in TABLE {
            let op = parse_op(e.name);
            let (sb, db) = op.bpp();
            match e.func {
                FnKind::Copy(_) | FnKind::Inplace(_) => {
                    let inplace = matches!(e.func, FnKind::Inplace(_));
                    for &w in widths_contig {
                        let slacks: &[usize] = if inplace { &[0] } else { &[0, 1, 7, 33] };
                        for (k, &slack) in slacks.iter().enumerate() {
                            let so = (w * 5 + k) % 17;
                            let doff = (w * 3 + k) % 19;
                            let sl = w * sb;
                            let dl = w * db + slack;
                            let end = doff + dl + 32;
                            let mode = if w % 11 == 0 {
                                1
                            } else if w == 31 {
                                2
                            } else {
                                0
                            };
                            fill_bytes(&mut src_buf[so..so + sl], mode);
                            if inplace {
                                fill_bytes(&mut work_buf[..end], mode);
                            } else {
                                work_buf[..end].fill(0xC5);
                            }
                            want_buf[..end].copy_from_slice(&work_buf[..end]);
                            for x in 0..w {
                                let mut p = [0u8; 4];
                                let mut q = [0u8; 4];
                                if inplace {
                                    p[..sb].copy_from_slice(&work_buf[doff + x * sb..][..sb]);
                                } else {
                                    p[..sb].copy_from_slice(&src_buf[so + x * sb..][..sb]);
                                }
                                op.apply(&p[..sb], &mut q[..db]);
                                want_buf[doff + x * db..][..db].copy_from_slice(&q[..db]);
                            }
                            got_buf[..end].copy_from_slice(&work_buf[..end]);
                            let res = match e.func {
                                FnKind::Copy(f) => {
                                    f(&src_buf[so..so + sl], &mut got_buf[doff..doff + dl])
                                }
                                FnKind::Inplace(f) => f(&mut got_buf[doff..doff + dl]),
                                _ => unreachable!(),
                            };
                            assert_eq!(res, Ok(()), "{} w={w} slack={slack} tier={perm}", e.name);
                            assert_eq!(
                                &got_buf[..end],
                                &want_buf[..end],
                                "{} w={w} slack={slack} tier={perm}",
                                e.name
                            );
                        }
                    }
                }
                FnKind::StridedCopy(_) | FnKind::StridedInplace(_) => {
                    let inplace = matches!(e.func, FnKind::StridedInplace(_));
                    for &w in widths_strided {
                        for h in [1usize, 3] {
                            let pads: &[(usize, usize)] = if inplace {
                                &[(0, 0), (13, 13)]
                            } else {
                                &[(0, 0), (0, 5), (3, 0), (13, 29)]
                            };
                            for &(sp, dp) in pads {
                                let ss = w * sb + sp;
                                let ds = w * db + dp;
                                let slack = if inplace { 0 } else { 19 };
                                let so = (w + h) % 17;
                                let doff = (w * 3 + h) % 19;
                                let sl = (h - 1) * ss + w * sb + slack;
                                let dl = (h - 1) * ds + w * db + slack;
                                let end = doff + dl + 32;
                                let mode = if w % 7 == 0 { 1 } else { 0 };
                                fill_bytes(&mut src_buf[so..so + sl], mode);
                                if inplace {
                                    fill_bytes(&mut work_buf[..end], mode);
                                } else {
                                    work_buf[..end].fill(0xC5);
                                }
                                want_buf[..end].copy_from_slice(&work_buf[..end]);
                                for y in 0..h {
                                    for x in 0..w {
                                        let mut p = [0u8; 4];
                                        let mut q = [0u8; 4];
                                        if inplace {
                                            p[..sb].copy_from_slice(
                                                &work_buf[doff + y * ds + x * sb..][..sb],
                                            );
                                        } else {
                                            p[..sb].copy_from_slice(
                                                &src_buf[so + y * ss + x * sb..][..sb],
                                            );
                                        }
                                        op.apply(&p[..sb], &mut q[..db]);
                                        want_buf[doff + y * ds + x * db..][..db]
                                            .copy_from_slice(&q[..db]);
                                    }
                                }
                                got_buf[..end].copy_from_slice(&work_buf[..end]);
                                let res = match e.func {
                                    FnKind::StridedCopy(f) => f(
                                        &src_buf[so..so + sl],
                                        &mut got_buf[doff..doff + dl],
                                        w,
                                        h,
                                        ss,
                                        ds,
                                    ),
                                    FnKind::StridedInplace(f) => {
                                        f(&mut got_buf[doff..doff + dl], w, h, ds)
                                    }
                                    _ => unreachable!(),
                                };
                                assert_eq!(
                                    res,
                                    Ok(()),
                                    "{} w={w} h={h} ss={ss} ds={ds} tier={perm}",
                                    e.name
                                );
                                assert_eq!(
                                    &got_buf[..end],
                                    &want_buf[..end],
                                    "{} w={w} h={h} ss={ss} ds={ds} tier={perm}",
                                    e.name
                                );
                            }
                        }
                    }
                }
            }
        }
    });
    std::eprintln!("all_168_bytes_functions: {report}");
}
