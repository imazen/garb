#[cfg(not(target_arch = "x86_64"))]
use archmage::prelude::*;

use super::swap_br_pixel;

// ===========================================================================
// x86-64 shared outlined scalar fallbacks (used on non-AVX2 x86-64 CPUs,
// such as Pentium/Celeron through Comet Lake, Atom/Jasper Lake, or generic VMs)
// ===========================================================================
// Note: intentionally uses `#[inline(never)]` WITHOUT `#[cold]` — marking tiny
// `incant!` scalar fallbacks `#[cold]` causes LLVM's `MachineBlockPlacement` to
// invert the entry `SizeError` branch into a taken `je` and emit a taken `jmp`
// over the fallback call on the hot AVX2 path (+0.3–0.4 ns per call).
//
// Byte positions are compile-time `const` generics so LLVM still auto-vectorizes
// these loops with baseline SSE2 on non-AVX2 x86-64 CPUs (~2 KiB total .text
// vs runtime-indexed scalar loops that run 4–7x slower without AVX2).

#[cfg(target_arch = "x86_64")]
mod x64_outlined {
    use super::swap_br_pixel;

    pub(super) const fn pack4(i0: u32, i1: u32, i2: u32, i3: u32) -> u32 {
        assert!(i0 < 4 && i1 < 4 && i2 < 4 && i3 < 4);
        i0 | (i1 << 2) | (i2 << 4) | (i3 << 6)
    }

    pub(super) const fn pack3(i0: u32, i1: u32, i2: u32) -> u32 {
        assert!(i0 < 4 && i1 < 4 && i2 < 4);
        i0 | (i1 << 2) | (i2 << 4)
    }

    pub(super) const fn pack_expand3(alpha_first: u32, c0: u32, c1: u32, c2: u32) -> u32 {
        assert!(alpha_first < 2 && c0 < 3 && c1 < 3 && c2 < 3);
        c0 | (c1 << 2) | (c2 << 4) | (alpha_first << 6)
    }

    #[inline(never)]
    pub(super) fn shuffle_4bpp_inplace<const IDX: u32>(row: &mut [u8]) {
        if IDX == pack4(2, 1, 0, 3) {
            for px in row.as_chunks_mut::<4>().0 {
                *px = swap_br_pixel(*px);
            }
            return;
        }
        if IDX == pack4(3, 2, 1, 0) {
            for px in row.as_chunks_mut::<4>().0 {
                *px = u32::from_ne_bytes(*px).swap_bytes().to_ne_bytes();
            }
            return;
        }
        let i0 = (IDX & 3) as usize;
        let i1 = ((IDX >> 2) & 3) as usize;
        let i2 = ((IDX >> 4) & 3) as usize;
        let i3 = ((IDX >> 6) & 3) as usize;
        for px in row.as_chunks_mut::<4>().0 {
            let s = *px;
            *px = [s[i0], s[i1], s[i2], s[i3]];
        }
    }

    #[inline(never)]
    pub(super) fn shuffle_4bpp_copy<const IDX: u32>(src: &[u8], dst: &mut [u8]) {
        if IDX == pack4(2, 1, 0, 3) {
            for (s, d) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<4>().0.iter_mut())
            {
                *d = swap_br_pixel(*s);
            }
            return;
        }
        if IDX == pack4(3, 2, 1, 0) {
            for (s, d) in src
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst.as_chunks_mut::<4>().0.iter_mut())
            {
                *d = u32::from_ne_bytes(*s).swap_bytes().to_ne_bytes();
            }
            return;
        }
        let i0 = (IDX & 3) as usize;
        let i1 = ((IDX >> 2) & 3) as usize;
        let i2 = ((IDX >> 4) & 3) as usize;
        let i3 = ((IDX >> 6) & 3) as usize;
        for (s, d) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
        {
            *d = [s[i0], s[i1], s[i2], s[i3]];
        }
    }

    #[inline(never)]
    pub(super) fn fill_alpha_4bpp<const A: usize>(row: &mut [u8]) {
        for px in row.as_chunks_mut::<4>().0 {
            px[A] = 0xFF;
        }
    }

    #[inline(never)]
    pub(super) fn expand_3to4<const SPEC: u32>(src: &[u8], dst: &mut [u8]) {
        let c0 = (SPEC & 3) as usize;
        let c1 = ((SPEC >> 2) & 3) as usize;
        let c2 = ((SPEC >> 4) & 3) as usize;
        let af = (SPEC >> 6) & 1;
        for (s, d) in src
            .as_chunks::<3>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
        {
            let (b0, b1, b2) = (s[c0], s[c1], s[c2]);
            *d = if af == 0 {
                [b0, b1, b2, 0xFF]
            } else {
                [0xFF, b0, b1, b2]
            };
        }
    }

    #[inline(never)]
    pub(super) fn strip_4to3<const SPEC: u32>(src: &[u8], dst: &mut [u8]) {
        let i0 = (SPEC & 3) as usize;
        let i1 = ((SPEC >> 2) & 3) as usize;
        let i2 = ((SPEC >> 4) & 3) as usize;
        for (s, d) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<3>().0.iter_mut())
        {
            *d = [s[i0], s[i1], s[i2]];
        }
    }

    #[inline(never)]
    pub(super) fn gray_to_4bpp<const ALPHA_FIRST: bool>(src: &[u8], dst: &mut [u8]) {
        for (&v, d) in src.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
            *d = if ALPHA_FIRST {
                [0xFF, v, v, v]
            } else {
                [v, v, v, 0xFF]
            };
        }
    }

    #[inline(never)]
    pub(super) fn gray_alpha_to_4bpp<const ALPHA_FIRST: bool>(src: &[u8], dst: &mut [u8]) {
        for (ga, d) in src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
        {
            let (g, a) = (ga[0], ga[1]);
            *d = if ALPHA_FIRST {
                [a, g, g, g]
            } else {
                [g, g, g, a]
            };
        }
    }

    #[inline(never)]
    pub(super) fn swap_bgr(row: &mut [u8]) {
        for px in row.as_chunks_mut::<3>().0 {
            px.swap(0, 2);
        }
    }

    #[inline(never)]
    pub(super) fn copy_swap_bgr(src: &[u8], dst: &mut [u8]) {
        for (s, d) in src
            .as_chunks::<3>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<3>().0.iter_mut())
        {
            *d = [s[2], s[1], s[0]];
        }
    }

    #[inline(never)]
    pub(super) fn convert_u8_to_u16(src: &[u8], dst: &mut [u8]) {
        for (&s, d) in src.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
            *d = [s, s];
        }
    }

    #[inline(never)]
    pub(super) fn convert_u16_to_u8(src: &[u8], dst: &mut [u8]) {
        for (s, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
            let v = u16::from_ne_bytes(*s);
            *d = ((v as u32 + 128) / 257) as u8;
        }
    }

    #[inline(never)]
    pub(super) fn gray_to_rgb(src: &[u8], dst: &mut [u8]) {
        for (&g, d) in src.iter().zip(dst.as_chunks_mut::<3>().0.iter_mut()) {
            *d = [g, g, g];
        }
    }

    #[inline(never)]
    pub(super) fn gray_alpha_to_rgb(src: &[u8], dst: &mut [u8]) {
        for (ga, d) in src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<3>().0.iter_mut())
        {
            let g = ga[0];
            *d = [g, g, g];
        }
    }

    #[inline(never)]
    pub(super) fn gray_to_gray_alpha(src: &[u8], dst: &mut [u8]) {
        for (&g, d) in src.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
            *d = [g, 0xFF];
        }
    }

    #[inline(never)]
    pub(super) fn gray_alpha_to_gray(src: &[u8], dst: &mut [u8]) {
        for (ga, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
            *d = ga[0];
        }
    }

    #[inline(never)]
    pub(super) fn strided_inplace(
        buf: &mut [u8],
        w: usize,
        h: usize,
        stride: usize,
        bpp: usize,
        row_fn: fn(&mut [u8]),
    ) {
        let row_bytes = w * bpp;
        for y in 0..h {
            row_fn(&mut buf[y * stride..][..row_bytes]);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn strided_copy(
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
        sbpp: usize,
        dbpp: usize,
        row_fn: fn(&[u8], &mut [u8]),
    ) {
        let s_bytes = w * sbpp;
        let d_bytes = w * dbpp;
        for y in 0..h {
            row_fn(&src[y * ss..][..s_bytes], &mut dst[y * ds..][..d_bytes]);
        }
    }
}

// ===========================================================================
// Core scalar row implementations (non-x86_64 specialized loops)
// ===========================================================================

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn swap_bgr_row_scalar(_token: ScalarToken, row: &mut [u8]) {
    for px in row.as_chunks_mut::<3>().0 {
        px.swap(0, 2);
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn copy_swap_bgr_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn rgba_to_rgb_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn bgra_to_rgb_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn swap_br_row_scalar(_token: ScalarToken, row: &mut [u8]) {
    for px in row.as_chunks_mut::<4>().0 {
        *px = swap_br_pixel(*px);
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn copy_swap_br_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        *d = swap_br_pixel(*s);
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn fill_alpha_row_scalar(_token: ScalarToken, row: &mut [u8]) {
    for px in row.as_chunks_mut::<4>().0 {
        px[3] = 0xFF;
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn rgb_to_bgra_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[2];
        d[1] = s[1];
        d[2] = s[0];
        d[3] = 0xFF;
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn rgb_to_rgba_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[0];
        d[1] = s[1];
        d[2] = s[2];
        d[3] = 0xFF;
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn gray_to_4bpp_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (&v, d) in src.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
        d[0] = v;
        d[1] = v;
        d[2] = v;
        d[3] = 0xFF;
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn gray_alpha_to_4bpp_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (ga, d) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = ga[0];
        d[1] = ga[0];
        d[2] = ga[0];
        d[3] = ga[1];
    }
}

// ===========================================================================
// ARGB/XRGB row implementations
// ===========================================================================

/// Rotate each 4-byte pixel left by 1: [a,b,c,d]→[b,c,d,a]. ARGB→RGBA, ABGR→BGRA.
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn rotate_left_row_scalar(_token: ScalarToken, row: &mut [u8]) {
    for px in row.as_chunks_mut::<4>().0 {
        let a = px[0];
        px[0] = px[1];
        px[1] = px[2];
        px[2] = px[3];
        px[3] = a;
    }
}

/// Rotate each 4-byte pixel right by 1: [a,b,c,d]→[d,a,b,c]. RGBA→ARGB, BGRA→ABGR.
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn rotate_right_row_scalar(_token: ScalarToken, row: &mut [u8]) {
    for px in row.as_chunks_mut::<4>().0 {
        let d = px[3];
        px[3] = px[2];
        px[2] = px[1];
        px[1] = px[0];
        px[0] = d;
    }
}

/// Reverse each 4-byte pixel: [a,b,c,d]→[d,c,b,a]. ARGB↔BGRA, ABGR↔RGBA.
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn reverse_4bpp_row_scalar(_token: ScalarToken, row: &mut [u8]) {
    for px in row.as_chunks_mut::<4>().0 {
        let v = u32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
        px.copy_from_slice(&v.swap_bytes().to_ne_bytes());
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn copy_rotate_left_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[1];
        d[1] = s[2];
        d[2] = s[3];
        d[3] = s[0];
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn copy_rotate_right_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[3];
        d[1] = s[0];
        d[2] = s[1];
        d[3] = s[2];
    }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn copy_reverse_4bpp_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = s[3];
        d[1] = s[2];
        d[2] = s[1];
        d[3] = s[0];
    }
}

/// Set byte 0 to 0xFF in each 4-byte pixel (XRGB/XBGR → ARGB/ABGR).
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn fill_alpha_first_row_scalar(_token: ScalarToken, row: &mut [u8]) {
    for px in row.as_chunks_mut::<4>().0 {
        px[0] = 0xFF;
    }
}

/// RGB → ARGB: [R,G,B] → [0xFF,R,G,B].
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn rgb_to_argb_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = 0xFF;
        d[1] = s[0];
        d[2] = s[1];
        d[3] = s[2];
    }
}

/// RGB → ABGR: [R,G,B] → [0xFF,B,G,R]. Same as BGR → ARGB.
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn rgb_to_abgr_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = 0xFF;
        d[1] = s[2];
        d[2] = s[1];
        d[3] = s[0];
    }
}

/// ARGB → RGB: [A,R,G,B] → [R,G,B]. Same as ABGR → BGR.
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn argb_to_rgb_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[1];
        d[1] = s[2];
        d[2] = s[3];
    }
}

/// ARGB → BGR: [A,R,G,B] → [B,G,R]. Same as ABGR → RGB.
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn argb_to_bgr_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (s, d) in src
        .as_chunks::<4>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        d[0] = s[3];
        d[1] = s[2];
        d[2] = s[1];
    }
}

/// Gray → ARGB: G → [0xFF,G,G,G].
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn gray_to_4bpp_alpha_first_row_scalar(_token: ScalarToken, src: &[u8], dst: &mut [u8]) {
    for (&v, d) in src.iter().zip(dst.as_chunks_mut::<4>().0.iter_mut()) {
        d[0] = 0xFF;
        d[1] = v;
        d[2] = v;
        d[3] = v;
    }
}

/// GrayAlpha → ARGB: [G,A] → [A,G,G,G].
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn gray_alpha_to_4bpp_alpha_first_row_scalar(
    _token: ScalarToken,
    src: &[u8],
    dst: &mut [u8],
) {
    for (ga, d) in src
        .as_chunks::<2>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<4>().0.iter_mut())
    {
        d[0] = ga[1];
        d[1] = ga[0];
        d[2] = ga[0];
        d[3] = ga[0];
    }
}

// ===========================================================================
// Core scalar contiguous & strided wrappers
// ===========================================================================

macro_rules! scalar_inplace_wrappers {
    ($impl_fn:ident, $strided_fn:ident, $row_fn:ident, $bpp:expr, $x64_fn:expr) => {
        #[inline(always)]
        pub(super) fn $impl_fn(_t: archmage::prelude::ScalarToken, b: &mut [u8]) {
            #[cfg(target_arch = "x86_64")]
            $x64_fn(b);
            #[cfg(not(target_arch = "x86_64"))]
            $row_fn(_t, b);
        }
        #[inline(always)]
        pub(super) fn $strided_fn(
            _t: archmage::prelude::ScalarToken,
            buf: &mut [u8],
            w: usize,
            h: usize,
            stride: usize,
        ) {
            #[cfg(target_arch = "x86_64")]
            x64_outlined::strided_inplace(buf, w, h, stride, $bpp, $x64_fn);
            #[cfg(not(target_arch = "x86_64"))]
            strided_inplace!($row_fn, _t, buf, w, h, stride, $bpp);
        }
    };
}

macro_rules! scalar_copy_wrappers {
    ($impl_fn:ident, $strided_fn:ident, $row_fn:ident, $sbpp:expr, $dbpp:expr, $x64_fn:expr) => {
        #[inline(always)]
        pub(super) fn $impl_fn(_t: archmage::prelude::ScalarToken, s: &[u8], d: &mut [u8]) {
            #[cfg(target_arch = "x86_64")]
            $x64_fn(s, d);
            #[cfg(not(target_arch = "x86_64"))]
            $row_fn(_t, s, d);
        }
        #[inline(always)]
        pub(super) fn $strided_fn(
            _t: archmage::prelude::ScalarToken,
            src: &[u8],
            dst: &mut [u8],
            w: usize,
            h: usize,
            ss: usize,
            ds: usize,
        ) {
            #[cfg(target_arch = "x86_64")]
            x64_outlined::strided_copy(src, dst, w, h, ss, ds, $sbpp, $dbpp, $x64_fn);
            #[cfg(not(target_arch = "x86_64"))]
            strided_copy!($row_fn, _t, src, dst, w, h, ss, ds, $sbpp, $dbpp);
        }
    };
}

scalar_inplace_wrappers!(
    swap_br_impl_scalar,
    swap_br_strided_scalar,
    swap_br_row_scalar,
    4,
    x64_outlined::shuffle_4bpp_inplace::<{ x64_outlined::pack4(2, 1, 0, 3) }>
);
scalar_inplace_wrappers!(
    rotate_left_impl_scalar,
    rotate_left_strided_scalar,
    rotate_left_row_scalar,
    4,
    x64_outlined::shuffle_4bpp_inplace::<{ x64_outlined::pack4(1, 2, 3, 0) }>
);
scalar_inplace_wrappers!(
    rotate_right_impl_scalar,
    rotate_right_strided_scalar,
    rotate_right_row_scalar,
    4,
    x64_outlined::shuffle_4bpp_inplace::<{ x64_outlined::pack4(3, 0, 1, 2) }>
);
scalar_inplace_wrappers!(
    reverse_4bpp_impl_scalar,
    reverse_4bpp_strided_scalar,
    reverse_4bpp_row_scalar,
    4,
    x64_outlined::shuffle_4bpp_inplace::<{ x64_outlined::pack4(3, 2, 1, 0) }>
);
scalar_inplace_wrappers!(
    fill_alpha_impl_scalar,
    fill_alpha_strided_scalar,
    fill_alpha_row_scalar,
    4,
    x64_outlined::fill_alpha_4bpp::<3>
);
scalar_inplace_wrappers!(
    fill_alpha_first_impl_scalar,
    fill_alpha_first_strided_scalar,
    fill_alpha_first_row_scalar,
    4,
    x64_outlined::fill_alpha_4bpp::<0>
);
scalar_inplace_wrappers!(
    swap_bgr_impl_scalar,
    swap_bgr_strided_scalar,
    swap_bgr_row_scalar,
    3,
    x64_outlined::swap_bgr
);

scalar_copy_wrappers!(
    copy_swap_br_impl_scalar,
    copy_swap_br_strided_scalar,
    copy_swap_br_row_scalar,
    4,
    4,
    x64_outlined::shuffle_4bpp_copy::<{ x64_outlined::pack4(2, 1, 0, 3) }>
);
scalar_copy_wrappers!(
    copy_rotate_left_impl_scalar,
    copy_rotate_left_strided_scalar,
    copy_rotate_left_row_scalar,
    4,
    4,
    x64_outlined::shuffle_4bpp_copy::<{ x64_outlined::pack4(1, 2, 3, 0) }>
);
scalar_copy_wrappers!(
    copy_rotate_right_impl_scalar,
    copy_rotate_right_strided_scalar,
    copy_rotate_right_row_scalar,
    4,
    4,
    x64_outlined::shuffle_4bpp_copy::<{ x64_outlined::pack4(3, 0, 1, 2) }>
);
scalar_copy_wrappers!(
    copy_reverse_4bpp_impl_scalar,
    copy_reverse_4bpp_strided_scalar,
    copy_reverse_4bpp_row_scalar,
    4,
    4,
    x64_outlined::shuffle_4bpp_copy::<{ x64_outlined::pack4(3, 2, 1, 0) }>
);
scalar_copy_wrappers!(
    copy_swap_bgr_impl_scalar,
    copy_swap_bgr_strided_scalar,
    copy_swap_bgr_row_scalar,
    3,
    3,
    x64_outlined::copy_swap_bgr
);
scalar_copy_wrappers!(
    rgb_to_bgra_impl_scalar,
    rgb_to_bgra_strided_scalar,
    rgb_to_bgra_row_scalar,
    3,
    4,
    x64_outlined::expand_3to4::<{ x64_outlined::pack_expand3(0, 2, 1, 0) }>
);
scalar_copy_wrappers!(
    rgb_to_rgba_impl_scalar,
    rgb_to_rgba_strided_scalar,
    rgb_to_rgba_row_scalar,
    3,
    4,
    x64_outlined::expand_3to4::<{ x64_outlined::pack_expand3(0, 0, 1, 2) }>
);
scalar_copy_wrappers!(
    rgb_to_argb_impl_scalar,
    rgb_to_argb_strided_scalar,
    rgb_to_argb_row_scalar,
    3,
    4,
    x64_outlined::expand_3to4::<{ x64_outlined::pack_expand3(1, 0, 1, 2) }>
);
scalar_copy_wrappers!(
    rgb_to_abgr_impl_scalar,
    rgb_to_abgr_strided_scalar,
    rgb_to_abgr_row_scalar,
    3,
    4,
    x64_outlined::expand_3to4::<{ x64_outlined::pack_expand3(1, 2, 1, 0) }>
);
scalar_copy_wrappers!(
    rgba_to_rgb_impl_scalar,
    rgba_to_rgb_strided_scalar,
    rgba_to_rgb_row_scalar,
    4,
    3,
    x64_outlined::strip_4to3::<{ x64_outlined::pack3(0, 1, 2) }>
);
scalar_copy_wrappers!(
    bgra_to_rgb_impl_scalar,
    bgra_to_rgb_strided_scalar,
    bgra_to_rgb_row_scalar,
    4,
    3,
    x64_outlined::strip_4to3::<{ x64_outlined::pack3(2, 1, 0) }>
);
scalar_copy_wrappers!(
    argb_to_rgb_impl_scalar,
    argb_to_rgb_strided_scalar,
    argb_to_rgb_row_scalar,
    4,
    3,
    x64_outlined::strip_4to3::<{ x64_outlined::pack3(1, 2, 3) }>
);
scalar_copy_wrappers!(
    argb_to_bgr_impl_scalar,
    argb_to_bgr_strided_scalar,
    argb_to_bgr_row_scalar,
    4,
    3,
    x64_outlined::strip_4to3::<{ x64_outlined::pack3(3, 2, 1) }>
);
scalar_copy_wrappers!(
    gray_to_4bpp_impl_scalar,
    gray_to_4bpp_strided_scalar,
    gray_to_4bpp_row_scalar,
    1,
    4,
    x64_outlined::gray_to_4bpp::<false>
);
scalar_copy_wrappers!(
    gray_to_4bpp_alpha_first_impl_scalar,
    gray_to_4bpp_alpha_first_strided_scalar,
    gray_to_4bpp_alpha_first_row_scalar,
    1,
    4,
    x64_outlined::gray_to_4bpp::<true>
);
scalar_copy_wrappers!(
    gray_alpha_to_4bpp_impl_scalar,
    gray_alpha_to_4bpp_strided_scalar,
    gray_alpha_to_4bpp_row_scalar,
    2,
    4,
    x64_outlined::gray_alpha_to_4bpp::<false>
);
scalar_copy_wrappers!(
    gray_alpha_to_4bpp_alpha_first_impl_scalar,
    gray_alpha_to_4bpp_alpha_first_strided_scalar,
    gray_alpha_to_4bpp_alpha_first_row_scalar,
    2,
    4,
    x64_outlined::gray_alpha_to_4bpp::<true>
);

// ===========================================================================
// Integer depth, gray layout, luma, and premultiplication
// ===========================================================================

#[cfg_attr(target_arch = "x86", allow(unused_imports))]
mod sample_ops {
    use archmage::prelude::*;

    // -----------------------------------------------------------------------
    // Depth conversion row implementations
    // -----------------------------------------------------------------------

    #[cfg(not(target_arch = "x86_64"))]
    pub(in crate::bytes) fn convert_u8_to_u16_row_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
    ) {
        for (s, d) in src.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
            d.copy_from_slice(&((*s as u16) * 257).to_ne_bytes());
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    pub(in crate::bytes) fn convert_u16_to_u8_row_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
    ) {
        for (s, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
            let v = u16::from_ne_bytes([s[0], s[1]]);
            *d = ((v as u32 + 128) / 257) as u8;
        }
    }

    // Depth contiguous wrappers
    #[inline(always)]
    pub(in crate::bytes) fn convert_u8_to_u16_impl_scalar(_t: ScalarToken, s: &[u8], d: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::convert_u8_to_u16(s, d);
        #[cfg(not(target_arch = "x86_64"))]
        convert_u8_to_u16_row_scalar(_t, s, d);
    }
    #[inline(always)]
    pub(in crate::bytes) fn convert_u16_to_u8_impl_scalar(_t: ScalarToken, s: &[u8], d: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::convert_u16_to_u8(s, d);
        #[cfg(not(target_arch = "x86_64"))]
        convert_u16_to_u8_row_scalar(_t, s, d);
    }

    // Depth strided wrappers
    #[inline(always)]
    pub(in crate::bytes) fn convert_u8_to_u16_strided_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::strided_copy(
            src,
            dst,
            w,
            h,
            ss,
            ds,
            1,
            2,
            super::x64_outlined::convert_u8_to_u16,
        );
        #[cfg(not(target_arch = "x86_64"))]
        for y in 0..h {
            convert_u8_to_u16_row_scalar(_t, &src[y * ss..][..w], &mut dst[y * ds..][..w * 2]);
        }
    }
    #[inline(always)]
    pub(in crate::bytes) fn convert_u16_to_u8_strided_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::strided_copy(
            src,
            dst,
            w,
            h,
            ss,
            ds,
            2,
            1,
            super::x64_outlined::convert_u16_to_u8,
        );
        #[cfg(not(target_arch = "x86_64"))]
        for y in 0..h {
            convert_u16_to_u8_row_scalar(_t, &src[y * ss..][..w * 2], &mut dst[y * ds..][..w]);
        }
    }

    // -----------------------------------------------------------------------
    // Gray layout conversion row implementations
    // -----------------------------------------------------------------------

    #[cfg(not(target_arch = "x86_64"))]
    pub(in crate::bytes) fn gray_to_rgb_row_scalar(_t: ScalarToken, src: &[u8], dst: &mut [u8]) {
        for (&g, d) in src.iter().zip(dst.as_chunks_mut::<3>().0.iter_mut()) {
            d[0] = g;
            d[1] = g;
            d[2] = g;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    pub(in crate::bytes) fn gray_alpha_to_rgb_row_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
    ) {
        for (ga, d) in src
            .as_chunks::<2>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<3>().0.iter_mut())
        {
            d[0] = ga[0];
            d[1] = ga[0];
            d[2] = ga[0];
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    pub(in crate::bytes) fn gray_to_gray_alpha_row_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
    ) {
        for (&g, d) in src.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
            d[0] = g;
            d[1] = 0xFF;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    pub(in crate::bytes) fn gray_alpha_to_gray_row_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
    ) {
        for (ga, d) in src.as_chunks::<2>().0.iter().zip(dst.iter_mut()) {
            *d = ga[0];
        }
    }
    pub(in crate::bytes) fn rgb_to_gray_identity_row_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
    ) {
        for (px, d) in src.as_chunks::<3>().0.iter().zip(dst.iter_mut()) {
            *d = px[0];
        }
    }
    pub(in crate::bytes) fn rgba_to_gray_identity_row_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
    ) {
        for (px, d) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
            *d = px[0];
        }
    }

    // Gray layout contiguous wrappers
    #[inline(always)]
    pub(in crate::bytes) fn gray_to_rgb_impl_scalar(_t: ScalarToken, s: &[u8], d: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::gray_to_rgb(s, d);
        #[cfg(not(target_arch = "x86_64"))]
        gray_to_rgb_row_scalar(_t, s, d);
    }
    #[inline(always)]
    pub(in crate::bytes) fn gray_alpha_to_rgb_impl_scalar(_t: ScalarToken, s: &[u8], d: &mut [u8]) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::gray_alpha_to_rgb(s, d);
        #[cfg(not(target_arch = "x86_64"))]
        gray_alpha_to_rgb_row_scalar(_t, s, d);
    }
    #[inline(always)]
    pub(in crate::bytes) fn gray_to_gray_alpha_impl_scalar(
        _t: ScalarToken,
        s: &[u8],
        d: &mut [u8],
    ) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::gray_to_gray_alpha(s, d);
        #[cfg(not(target_arch = "x86_64"))]
        gray_to_gray_alpha_row_scalar(_t, s, d);
    }
    #[inline(always)]
    pub(in crate::bytes) fn gray_alpha_to_gray_impl_scalar(
        _t: ScalarToken,
        s: &[u8],
        d: &mut [u8],
    ) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::gray_alpha_to_gray(s, d);
        #[cfg(not(target_arch = "x86_64"))]
        gray_alpha_to_gray_row_scalar(_t, s, d);
    }
    pub(in crate::bytes) fn rgb_to_gray_identity_impl_scalar(
        t: ScalarToken,
        s: &[u8],
        d: &mut [u8],
    ) {
        rgb_to_gray_identity_row_scalar(t, s, d);
    }
    pub(in crate::bytes) fn rgba_to_gray_identity_impl_scalar(
        t: ScalarToken,
        s: &[u8],
        d: &mut [u8],
    ) {
        rgba_to_gray_identity_row_scalar(t, s, d);
    }

    // Gray layout strided wrappers
    #[inline(always)]
    pub(in crate::bytes) fn gray_to_rgb_strided_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::strided_copy(
            src,
            dst,
            w,
            h,
            ss,
            ds,
            1,
            3,
            super::x64_outlined::gray_to_rgb,
        );
        #[cfg(not(target_arch = "x86_64"))]
        for y in 0..h {
            gray_to_rgb_row_scalar(_t, &src[y * ss..][..w], &mut dst[y * ds..][..w * 3]);
        }
    }
    #[inline(always)]
    pub(in crate::bytes) fn gray_alpha_to_rgb_strided_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::strided_copy(
            src,
            dst,
            w,
            h,
            ss,
            ds,
            2,
            3,
            super::x64_outlined::gray_alpha_to_rgb,
        );
        #[cfg(not(target_arch = "x86_64"))]
        for y in 0..h {
            gray_alpha_to_rgb_row_scalar(_t, &src[y * ss..][..w * 2], &mut dst[y * ds..][..w * 3]);
        }
    }
    #[inline(always)]
    pub(in crate::bytes) fn gray_to_gray_alpha_strided_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::strided_copy(
            src,
            dst,
            w,
            h,
            ss,
            ds,
            1,
            2,
            super::x64_outlined::gray_to_gray_alpha,
        );
        #[cfg(not(target_arch = "x86_64"))]
        for y in 0..h {
            gray_to_gray_alpha_row_scalar(_t, &src[y * ss..][..w], &mut dst[y * ds..][..w * 2]);
        }
    }
    #[inline(always)]
    pub(in crate::bytes) fn gray_alpha_to_gray_strided_scalar(
        _t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        #[cfg(target_arch = "x86_64")]
        super::x64_outlined::strided_copy(
            src,
            dst,
            w,
            h,
            ss,
            ds,
            2,
            1,
            super::x64_outlined::gray_alpha_to_gray,
        );
        #[cfg(not(target_arch = "x86_64"))]
        for y in 0..h {
            gray_alpha_to_gray_row_scalar(_t, &src[y * ss..][..w * 2], &mut dst[y * ds..][..w]);
        }
    }
    pub(in crate::bytes) fn rgb_to_gray_identity_strided_scalar(
        t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        for y in 0..h {
            rgb_to_gray_identity_row_scalar(t, &src[y * ss..][..w * 3], &mut dst[y * ds..][..w]);
        }
    }
    pub(in crate::bytes) fn rgba_to_gray_identity_strided_scalar(
        t: ScalarToken,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        for y in 0..h {
            rgba_to_gray_identity_row_scalar(t, &src[y * ss..][..w * 4], &mut dst[y * ds..][..w]);
        }
    }

    // -----------------------------------------------------------------------
    // Weighted luma conversion row implementations (shared across matrices)
    // -----------------------------------------------------------------------

    #[inline(never)]
    fn luma_3bpp_row(src: &[u8], dst: &mut [u8], weights: u32) {
        let w_r = (weights & 0xFF) as u16;
        let w_g = ((weights >> 8) & 0xFF) as u16;
        let w_b = ((weights >> 16) & 0xFF) as u16;
        for (px, d) in src.as_chunks::<3>().0.iter().zip(dst.iter_mut()) {
            *d = ((px[0] as u16 * w_r + px[1] as u16 * w_g + px[2] as u16 * w_b + 128) >> 8) as u8;
        }
    }

    #[inline(never)]
    fn luma_4bpp_row(src: &[u8], dst: &mut [u8], weights: u32) {
        let w_r = (weights & 0xFF) as u16;
        let w_g = ((weights >> 8) & 0xFF) as u16;
        let w_b = ((weights >> 16) & 0xFF) as u16;
        for (px, d) in src.as_chunks::<4>().0.iter().zip(dst.iter_mut()) {
            *d = ((px[0] as u16 * w_r + px[1] as u16 * w_g + px[2] as u16 * w_b + 128) >> 8) as u8;
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn luma_3bpp_strided_row(
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
        weights: u32,
    ) {
        for y in 0..h {
            luma_3bpp_row(&src[y * ss..][..w * 3], &mut dst[y * ds..][..w], weights);
        }
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn luma_4bpp_strided_row(
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
        weights: u32,
    ) {
        for y in 0..h {
            luma_4bpp_row(&src[y * ss..][..w * 4], &mut dst[y * ds..][..w], weights);
        }
    }

    macro_rules! luma_scalar_all {
        (
            $r:expr, $g:expr, $b:expr;
            $rgb_row:ident, $rgb_impl:ident, $rgb_strided:ident;
            $bgr_row:ident, $bgr_impl:ident, $bgr_strided:ident;
            $rgba_row:ident, $rgba_impl:ident, $rgba_strided:ident;
            $bgra_row:ident, $bgra_impl:ident, $bgra_strided:ident;
        ) => {
            #[inline(always)]
            pub(in crate::bytes) fn $rgb_row(_t: ScalarToken, s: &[u8], d: &mut [u8]) {
                luma_3bpp_row(s, d, ($r as u32) | (($g as u32) << 8) | (($b as u32) << 16));
            }
            #[inline(always)]
            pub(in crate::bytes) fn $bgr_row(_t: ScalarToken, s: &[u8], d: &mut [u8]) {
                luma_3bpp_row(s, d, ($b as u32) | (($g as u32) << 8) | (($r as u32) << 16));
            }
            #[inline(always)]
            pub(in crate::bytes) fn $rgba_row(_t: ScalarToken, s: &[u8], d: &mut [u8]) {
                luma_4bpp_row(s, d, ($r as u32) | (($g as u32) << 8) | (($b as u32) << 16));
            }
            #[inline(always)]
            pub(in crate::bytes) fn $bgra_row(_t: ScalarToken, s: &[u8], d: &mut [u8]) {
                luma_4bpp_row(s, d, ($b as u32) | (($g as u32) << 8) | (($r as u32) << 16));
            }
            #[inline(always)]
            pub(in crate::bytes) fn $rgb_impl(t: ScalarToken, s: &[u8], d: &mut [u8]) {
                $rgb_row(t, s, d);
            }
            #[inline(always)]
            pub(in crate::bytes) fn $bgr_impl(t: ScalarToken, s: &[u8], d: &mut [u8]) {
                $bgr_row(t, s, d);
            }
            #[inline(always)]
            pub(in crate::bytes) fn $rgba_impl(t: ScalarToken, s: &[u8], d: &mut [u8]) {
                $rgba_row(t, s, d);
            }
            #[inline(always)]
            pub(in crate::bytes) fn $bgra_impl(t: ScalarToken, s: &[u8], d: &mut [u8]) {
                $bgra_row(t, s, d);
            }
            #[inline(always)]
            pub(in crate::bytes) fn $rgb_strided(
                _t: ScalarToken,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                luma_3bpp_strided_row(
                    src,
                    dst,
                    w,
                    h,
                    ss,
                    ds,
                    ($r as u32) | (($g as u32) << 8) | (($b as u32) << 16),
                );
            }
            #[inline(always)]
            pub(in crate::bytes) fn $bgr_strided(
                _t: ScalarToken,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                luma_3bpp_strided_row(
                    src,
                    dst,
                    w,
                    h,
                    ss,
                    ds,
                    ($b as u32) | (($g as u32) << 8) | (($r as u32) << 16),
                );
            }
            #[inline(always)]
            pub(in crate::bytes) fn $rgba_strided(
                _t: ScalarToken,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                luma_4bpp_strided_row(
                    src,
                    dst,
                    w,
                    h,
                    ss,
                    ds,
                    ($r as u32) | (($g as u32) << 8) | (($b as u32) << 16),
                );
            }
            #[inline(always)]
            pub(in crate::bytes) fn $bgra_strided(
                _t: ScalarToken,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                luma_4bpp_strided_row(
                    src,
                    dst,
                    w,
                    h,
                    ss,
                    ds,
                    ($b as u32) | (($g as u32) << 8) | (($r as u32) << 16),
                );
            }
        };
    }

    luma_scalar_all!(
        54, 183, 19;
        rgb_to_gray_bt709_row_scalar, rgb_to_gray_bt709_impl_scalar, rgb_to_gray_bt709_strided_scalar;
        bgr_to_gray_bt709_row_scalar, bgr_to_gray_bt709_impl_scalar, bgr_to_gray_bt709_strided_scalar;
        rgba_to_gray_bt709_row_scalar, rgba_to_gray_bt709_impl_scalar, rgba_to_gray_bt709_strided_scalar;
        bgra_to_gray_bt709_row_scalar, bgra_to_gray_bt709_impl_scalar, bgra_to_gray_bt709_strided_scalar;
    );
    luma_scalar_all!(
        77, 150, 29;
        rgb_to_gray_bt601_row_scalar, rgb_to_gray_bt601_impl_scalar, rgb_to_gray_bt601_strided_scalar;
        bgr_to_gray_bt601_row_scalar, bgr_to_gray_bt601_impl_scalar, bgr_to_gray_bt601_strided_scalar;
        rgba_to_gray_bt601_row_scalar, rgba_to_gray_bt601_impl_scalar, rgba_to_gray_bt601_strided_scalar;
        bgra_to_gray_bt601_row_scalar, bgra_to_gray_bt601_impl_scalar, bgra_to_gray_bt601_strided_scalar;
    );
    luma_scalar_all!(
        67, 174, 15;
        rgb_to_gray_bt2020_row_scalar, rgb_to_gray_bt2020_impl_scalar, rgb_to_gray_bt2020_strided_scalar;
        bgr_to_gray_bt2020_row_scalar, bgr_to_gray_bt2020_impl_scalar, bgr_to_gray_bt2020_strided_scalar;
        rgba_to_gray_bt2020_row_scalar, rgba_to_gray_bt2020_impl_scalar, rgba_to_gray_bt2020_strided_scalar;
        bgra_to_gray_bt2020_row_scalar, bgra_to_gray_bt2020_impl_scalar, bgra_to_gray_bt2020_strided_scalar;
    );

    // -----------------------------------------------------------------------
    // u8 alpha premultiplication (RGBA, alpha-last)
    // -----------------------------------------------------------------------
    //
    // Premultiply: c' = (c * a + 128 + ((c * a + 128) >> 8)) >> 8
    //
    // This is the exact integer formula for round(c * a / 255). The naive
    // `(c * a + 127) / 255` is also exact but uses division; the shift-based
    // form above is equivalent and faster. Proof: for all (c, a) in [0,255]²,
    // both formulas produce the same result, which equals round(c * a / 255.0).
    //
    // Alpha channel is preserved unchanged.

    /// Fast exact div-by-255: round(x * a / 255).
    ///
    /// Computed in `u16` (`255 * 255 + 128 = 65_153`, `t + (t >> 8) <= 65_407`)
    /// so vector lanes stay 16-bit wide and avoid the unnecessary `u8 -> u32 -> u16`
    /// round-trip that triggers an LLVM <= 23.x AArch64 big-endian codegen bug
    /// (`tryCombineMULLWithUZP1`, fixed in LLVM 24).
    #[inline(always)]
    fn premul_u8(c: u8, a: u8) -> u8 {
        let t = c as u16 * a as u16 + 128;
        ((t + (t >> 8)) >> 8) as u8
    }

    #[autoversion(v3, neon, wasm128)]
    pub(in crate::bytes) fn premul_u8_impl(buf: &mut [u8]) {
        for px in buf.as_chunks_mut::<4>().0.iter_mut() {
            let a = px[3];
            px[0] = premul_u8(px[0], a);
            px[1] = premul_u8(px[1], a);
            px[2] = premul_u8(px[2], a);
        }
    }

    #[autoversion(v3, neon, wasm128)]
    pub(in crate::bytes) fn premul_u8_copy_impl(src: &[u8], dst: &mut [u8]) {
        for (s, d) in src
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<4>().0.iter_mut())
        {
            let a = s[3];
            d[0] = premul_u8(s[0], a);
            d[1] = premul_u8(s[1], a);
            d[2] = premul_u8(s[2], a);
            d[3] = a;
        }
    }

    #[autoversion(v3, neon, wasm128)]
    pub(in crate::bytes) fn premul_u8_strided_impl(
        buf: &mut [u8],
        w: usize,
        h: usize,
        stride: usize,
    ) {
        for y in 0..h {
            for px in buf[y * stride..][..w * 4].as_chunks_mut::<4>().0.iter_mut() {
                let a = px[3];
                px[0] = premul_u8(px[0], a);
                px[1] = premul_u8(px[1], a);
                px[2] = premul_u8(px[2], a);
            }
        }
    }

    #[autoversion(v3, neon, wasm128)]
    pub(in crate::bytes) fn premul_u8_copy_strided_impl(
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        for y in 0..h {
            for (s, d) in src[y * ss..][..w * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst[y * ds..][..w * 4].as_chunks_mut::<4>().0.iter_mut())
            {
                let a = s[3];
                d[0] = premul_u8(s[0], a);
                d[1] = premul_u8(s[1], a);
                d[2] = premul_u8(s[2], a);
                d[3] = a;
            }
        }
    }
}

pub(super) use sample_ops::*;
