use archmage::prelude::*;

// ===========================================================================
// WASM SIMD128 — shared 4bpp kernels & rite row implementations
// ===========================================================================

#[rite]
fn shuffle_4bpp_inplace_row_wasm128(_token: Wasm128Token, row: &mut [u8], mask: v128) {
    let (chunks, rem) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = v128_load(chunk);
        v128_store(chunk, i8x16_swizzle(v, mask));
    }
    let rem_len = rem.len() & 12;
    for px in rem[..rem_len].as_chunks_mut::<4>().0 {
        let v = u32x4_splat(u32::from_ne_bytes(*px));
        *px = u32x4_extract_lane::<0>(i8x16_swizzle(v, mask)).to_ne_bytes();
    }
}

#[target_feature(enable = "simd128")]
#[inline(never)]
fn shuffle_4bpp_inplace_strided_wasm128(
    t: Wasm128Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
    mask: v128,
) {
    strided_inplace!(
        |tok, r| shuffle_4bpp_inplace_row_wasm128(tok, r, mask),
        t,
        buf,
        w,
        h,
        stride,
        4
    );
}

#[rite]
fn shuffle_4bpp_copy_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8], mask: v128) {
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<16>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = v128_load(s);
        v128_store(d, i8x16_swizzle(v, mask));
    }
    let rem_len = s_rem.len() & 12;
    for (s, d) in s_rem[..rem_len]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(d_rem[..rem_len].as_chunks_mut::<4>().0.iter_mut())
    {
        let v = u32x4_splat(u32::from_ne_bytes(*s));
        *d = u32x4_extract_lane::<0>(i8x16_swizzle(v, mask)).to_ne_bytes();
    }
}

#[target_feature(enable = "simd128")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn shuffle_4bpp_copy_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    mask: v128,
) {
    strided_copy!(
        |tok, sr, dr| shuffle_4bpp_copy_row_wasm128(tok, sr, dr, mask),
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        4,
        4
    );
}

#[rite]
fn or_4bpp_inplace_row_wasm128(_token: Wasm128Token, row: &mut [u8], alpha: u32) {
    let alpha_v = u32x4_splat(alpha);
    let (chunks, rem) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = v128_load(chunk);
        v128_store(chunk, v128_or(v, alpha_v));
    }
    let rem_len = rem.len() & 12;
    for px in rem[..rem_len].as_chunks_mut::<4>().0 {
        *px = (u32::from_ne_bytes(*px) | alpha).to_ne_bytes();
    }
}

#[target_feature(enable = "simd128")]
#[inline(never)]
fn or_4bpp_inplace_strided_wasm128(
    t: Wasm128Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
    alpha: u32,
) {
    strided_inplace!(
        |tok, r| or_4bpp_inplace_row_wasm128(tok, r, alpha),
        t,
        buf,
        w,
        h,
        stride,
        4
    );
}

#[rite]
pub(super) fn swap_br_row_wasm128(token: Wasm128Token, row: &mut [u8]) {
    let mask = i8x16(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    shuffle_4bpp_inplace_row_wasm128(token, row, mask);
}

#[rite]
pub(super) fn copy_swap_br_row_wasm128(token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let mask = i8x16(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    shuffle_4bpp_copy_row_wasm128(token, src, dst, mask);
}

#[rite]
pub(super) fn fill_alpha_row_wasm128(token: Wasm128Token, row: &mut [u8]) {
    or_4bpp_inplace_row_wasm128(token, row, 0xFF00_0000);
}

#[rite]
pub(super) fn rgb_to_bgra_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let shuf = i8x16(2, 1, 0, -128, 5, 4, 3, -128, 8, 7, 6, -128, 11, 10, 9, -128);
    let alpha = u32x4_splat(0xFF000000);
    let npx = (src.len() / 3).min(dst.len() / 4);
    let src = &src[..npx * 3];
    let dst = &mut dst[..npx * 4];
    let (mut is, mut id) = (0, 0);
    while let (Some(s), Some(d)) = (
        src.get(is..).and_then(|r| r.first_chunk::<16>()),
        dst.get_mut(id..).and_then(|r| r.first_chunk_mut::<16>()),
    ) {
        v128_store(d, v128_or(i8x16_swizzle(v128_load(s), shuf), alpha));
        is += 12;
        id += 16;
    }
    let rem_len = (src.len() - is) & 15;
    if let (Some(sr), Some(dr)) = (src.get(is..is + rem_len), dst.get_mut(id..)) {
        let s_px = sr.as_chunks::<3>().0;
        let d_px = dr.as_chunks_mut::<4>().0;
        for j in 0..s_px.len().min(d_px.len()) {
            let s = s_px[j];
            d_px[j] = (s[2] as u32 | ((s[1] as u32) << 8) | ((s[0] as u32) << 16) | 0xFF00_0000)
                .to_ne_bytes();
        }
    }
}

#[rite]
pub(super) fn rgb_to_rgba_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let shuf = i8x16(0, 1, 2, -128, 3, 4, 5, -128, 6, 7, 8, -128, 9, 10, 11, -128);
    let alpha = u32x4_splat(0xFF000000);
    let npx = (src.len() / 3).min(dst.len() / 4);
    let src = &src[..npx * 3];
    let dst = &mut dst[..npx * 4];
    let (mut is, mut id) = (0, 0);
    while let (Some(s), Some(d)) = (
        src.get(is..).and_then(|r| r.first_chunk::<16>()),
        dst.get_mut(id..).and_then(|r| r.first_chunk_mut::<16>()),
    ) {
        v128_store(d, v128_or(i8x16_swizzle(v128_load(s), shuf), alpha));
        is += 12;
        id += 16;
    }
    let rem_len = (src.len() - is) & 15;
    if let (Some(sr), Some(dr)) = (src.get(is..is + rem_len), dst.get_mut(id..)) {
        let s_px = sr.as_chunks::<3>().0;
        let d_px = dr.as_chunks_mut::<4>().0;
        for j in 0..s_px.len().min(d_px.len()) {
            let s = s_px[j];
            d_px[j] = (s[0] as u32 | ((s[1] as u32) << 8) | ((s[2] as u32) << 16) | 0xFF00_0000)
                .to_ne_bytes();
        }
    }
}

#[rite]
pub(super) fn gray_to_4bpp_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let m0 = i8x16(0, 0, 0, -128, 1, 1, 1, -128, 2, 2, 2, -128, 3, 3, 3, -128);
    let m1 = i8x16(4, 4, 4, -128, 5, 5, 5, -128, 6, 6, 6, -128, 7, 7, 7, -128);
    let m2 = i8x16(
        8, 8, 8, -128, 9, 9, 9, -128, 10, 10, 10, -128, 11, 11, 11, -128,
    );
    let m3 = i8x16(
        12, 12, 12, -128, 13, 13, 13, -128, 14, 14, 14, -128, 15, 15, 15, -128,
    );
    let masks = [m0, m1, m2, m3];
    let alpha = u32x4_splat(0xFF000000);
    let npx = src.len().min(dst.len() / 4);
    let (s_chunks, s_rem) = src[..npx].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 4].as_chunks_mut::<64>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let grays = v128_load(s);
        let d4 = d.as_chunks_mut::<16>().0;
        for (j, out) in d4.iter_mut().enumerate() {
            v128_store(out, v128_or(i8x16_swizzle(grays, masks[j]), alpha));
        }
    }
    for (&v, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
        let g = v as u32;
        *d = (g | (g << 8) | (g << 16) | 0xFF00_0000).to_ne_bytes();
    }
}

#[rite]
pub(super) fn gray_alpha_to_4bpp_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let m0 = i8x16(0, 0, 0, 1, 2, 2, 2, 3, 4, 4, 4, 5, 6, 6, 6, 7);
    let m1 = i8x16(8, 8, 8, 9, 10, 10, 10, 11, 12, 12, 12, 13, 14, 14, 14, 15);
    let npx = (src.len() / 2).min(dst.len() / 4);
    let (s_chunks, s_rem) = src[..npx * 2].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 4].as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let gas = v128_load(s);
        let [d0, d1] = d.as_chunks_mut::<16>().0 else {
            unreachable!()
        };
        v128_store(d0, i8x16_swizzle(gas, m0));
        v128_store(d1, i8x16_swizzle(gas, m1));
    }
    for (ga, d) in s_rem
        .as_chunks::<2>()
        .0
        .iter()
        .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        let g = ga[0] as u32;
        *d = (g | (g << 8) | (g << 16) | ((ga[1] as u32) << 24)).to_ne_bytes();
    }
}

// 3bpp swap in-place on WASM: 4 pixels per iter with passthrough
#[rite]
pub(super) fn swap_bgr_row_wasm128(_token: Wasm128Token, row: &mut [u8]) {
    let mask = i8x16(2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 12, 13, 14, 15);
    let mut i = 0;
    while let Some(win) = row.get_mut(i..).and_then(|r| r.first_chunk_mut::<16>()) {
        let v = v128_load(win);
        let mut tmp = [0u8; 16];
        v128_store(&mut tmp, i8x16_swizzle(v, mask));
        win[..12].copy_from_slice(&tmp[..12]);
        i += 12;
    }
    let rem_len = (row.len() - i) & 15;
    if let Some(rem) = row.get_mut(i..i + rem_len) {
        for px in rem.as_chunks_mut::<3>().0 {
            px.swap(0, 2);
        }
    }
}

// 3bpp swap copy on WASM
#[rite]
pub(super) fn copy_swap_bgr_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let mask = i8x16(2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 12, 13, 14, 15);
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    let mut i = 0;
    while let (Some(s), Some(d)) = (
        src.get(i..).and_then(|r| r.first_chunk::<16>()),
        dst.get_mut(i..).and_then(|r| r.first_chunk_mut::<16>()),
    ) {
        let v = v128_load(s);
        v128_store(d, i8x16_swizzle(v, mask));
        i += 12;
    }
    let rem_len = (n - i) & 15;
    if let (Some(sr), Some(dr)) = (src.get(i..i + rem_len), dst.get_mut(i..i + rem_len)) {
        let s_px = sr.as_chunks::<3>().0;
        let d_px = dr.as_chunks_mut::<3>().0;
        for j in 0..s_px.len().min(d_px.len()) {
            d_px[j] = [s_px[j][2], s_px[j][1], s_px[j][0]];
        }
    }
}

// 4→3 strip alpha (keep order) on WASM
#[rite]
pub(super) fn rgba_to_rgb_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let mask = i8x16(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    let npx = (src.len() / 4).min(dst.len() / 3);
    let (s_chunks, s_rem) = src[..npx * 4].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 3].as_chunks_mut::<12>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = v128_load(s);
        let mut tmp = [0u8; 16];
        v128_store(&mut tmp, i8x16_swizzle(v, mask));
        d.copy_from_slice(&tmp[..12]);
    }
    let s_px = s_rem.as_chunks::<4>().0;
    let d_px = d_rem.as_chunks_mut::<3>().0;
    for j in 0..s_px.len().min(d_px.len()) {
        d_px[j] = [s_px[j][0], s_px[j][1], s_px[j][2]];
    }
}

// 4→3 strip alpha + swap on WASM (BGRA→RGB)
#[rite]
pub(super) fn bgra_to_rgb_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let mask = i8x16(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
    let npx = (src.len() / 4).min(dst.len() / 3);
    let (s_chunks, s_rem) = src[..npx * 4].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 3].as_chunks_mut::<12>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = v128_load(s);
        let mut tmp = [0u8; 16];
        v128_store(&mut tmp, i8x16_swizzle(v, mask));
        d.copy_from_slice(&tmp[..12]);
    }
    let s_px = s_rem.as_chunks::<4>().0;
    let d_px = d_rem.as_chunks_mut::<3>().0;
    for j in 0..s_px.len().min(d_px.len()) {
        d_px[j] = [s_px[j][2], s_px[j][1], s_px[j][0]];
    }
}

// ===========================================================================
// WASM SIMD128 — ARGB/XRGB rite row implementations
// ===========================================================================

#[rite]
pub(super) fn rotate_left_row_wasm128(token: Wasm128Token, row: &mut [u8]) {
    let mask = i8x16(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);
    shuffle_4bpp_inplace_row_wasm128(token, row, mask);
}

#[rite]
pub(super) fn copy_rotate_left_row_wasm128(token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let mask = i8x16(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);
    shuffle_4bpp_copy_row_wasm128(token, src, dst, mask);
}

#[rite]
pub(super) fn rotate_right_row_wasm128(token: Wasm128Token, row: &mut [u8]) {
    let mask = i8x16(3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14);
    shuffle_4bpp_inplace_row_wasm128(token, row, mask);
}

#[rite]
pub(super) fn copy_rotate_right_row_wasm128(token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let mask = i8x16(3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14);
    shuffle_4bpp_copy_row_wasm128(token, src, dst, mask);
}

#[rite]
pub(super) fn reverse_4bpp_row_wasm128(token: Wasm128Token, row: &mut [u8]) {
    let mask = i8x16(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    shuffle_4bpp_inplace_row_wasm128(token, row, mask);
}

#[rite]
pub(super) fn copy_reverse_4bpp_row_wasm128(token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let mask = i8x16(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    shuffle_4bpp_copy_row_wasm128(token, src, dst, mask);
}

#[rite]
pub(super) fn fill_alpha_first_row_wasm128(token: Wasm128Token, row: &mut [u8]) {
    or_4bpp_inplace_row_wasm128(token, row, 0x0000_00FF);
}

#[rite]
pub(super) fn rgb_to_argb_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let shuf = i8x16(-128, 0, 1, 2, -128, 3, 4, 5, -128, 6, 7, 8, -128, 9, 10, 11);
    let alpha = u32x4_splat(0x000000FF);
    let npx = (src.len() / 3).min(dst.len() / 4);
    let src = &src[..npx * 3];
    let dst = &mut dst[..npx * 4];
    let (mut is, mut id) = (0, 0);
    while let (Some(s), Some(d)) = (
        src.get(is..).and_then(|r| r.first_chunk::<16>()),
        dst.get_mut(id..).and_then(|r| r.first_chunk_mut::<16>()),
    ) {
        v128_store(d, v128_or(i8x16_swizzle(v128_load(s), shuf), alpha));
        is += 12;
        id += 16;
    }
    let rem_len = (src.len() - is) & 15;
    if let (Some(sr), Some(dr)) = (src.get(is..is + rem_len), dst.get_mut(id..)) {
        let s_px = sr.as_chunks::<3>().0;
        let d_px = dr.as_chunks_mut::<4>().0;
        for j in 0..s_px.len().min(d_px.len()) {
            let s = s_px[j];
            d_px[j] = [0xFF, s[0], s[1], s[2]];
        }
    }
}

#[rite]
pub(super) fn rgb_to_abgr_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let shuf = i8x16(-128, 2, 1, 0, -128, 5, 4, 3, -128, 8, 7, 6, -128, 11, 10, 9);
    let alpha = u32x4_splat(0x000000FF);
    let npx = (src.len() / 3).min(dst.len() / 4);
    let src = &src[..npx * 3];
    let dst = &mut dst[..npx * 4];
    let (mut is, mut id) = (0, 0);
    while let (Some(s), Some(d)) = (
        src.get(is..).and_then(|r| r.first_chunk::<16>()),
        dst.get_mut(id..).and_then(|r| r.first_chunk_mut::<16>()),
    ) {
        v128_store(d, v128_or(i8x16_swizzle(v128_load(s), shuf), alpha));
        is += 12;
        id += 16;
    }
    let rem_len = (src.len() - is) & 15;
    if let (Some(sr), Some(dr)) = (src.get(is..is + rem_len), dst.get_mut(id..)) {
        let s_px = sr.as_chunks::<3>().0;
        let d_px = dr.as_chunks_mut::<4>().0;
        for j in 0..s_px.len().min(d_px.len()) {
            let s = s_px[j];
            d_px[j] = [0xFF, s[2], s[1], s[0]];
        }
    }
}

#[rite]
pub(super) fn argb_to_rgb_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let mask = i8x16(1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, -1, -1, -1, -1);
    let npx = (src.len() / 4).min(dst.len() / 3);
    let (s_chunks, s_rem) = src[..npx * 4].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 3].as_chunks_mut::<12>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = v128_load(s);
        let mut tmp = [0u8; 16];
        v128_store(&mut tmp, i8x16_swizzle(v, mask));
        d.copy_from_slice(&tmp[..12]);
    }
    let s_px = s_rem.as_chunks::<4>().0;
    let d_px = d_rem.as_chunks_mut::<3>().0;
    for j in 0..s_px.len().min(d_px.len()) {
        d_px[j] = [s_px[j][1], s_px[j][2], s_px[j][3]];
    }
}

#[rite]
pub(super) fn argb_to_bgr_row_wasm128(_token: Wasm128Token, src: &[u8], dst: &mut [u8]) {
    let mask = i8x16(3, 2, 1, 7, 6, 5, 11, 10, 9, 15, 14, 13, -1, -1, -1, -1);
    let npx = (src.len() / 4).min(dst.len() / 3);
    let (s_chunks, s_rem) = src[..npx * 4].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 3].as_chunks_mut::<12>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = v128_load(s);
        let mut tmp = [0u8; 16];
        v128_store(&mut tmp, i8x16_swizzle(v, mask));
        d.copy_from_slice(&tmp[..12]);
    }
    let s_px = s_rem.as_chunks::<4>().0;
    let d_px = d_rem.as_chunks_mut::<3>().0;
    for j in 0..s_px.len().min(d_px.len()) {
        d_px[j] = [s_px[j][3], s_px[j][2], s_px[j][1]];
    }
}

#[rite]
pub(super) fn gray_to_4bpp_alpha_first_row_wasm128(
    _token: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
) {
    let m0 = i8x16(-128, 0, 0, 0, -128, 1, 1, 1, -128, 2, 2, 2, -128, 3, 3, 3);
    let m1 = i8x16(-128, 4, 4, 4, -128, 5, 5, 5, -128, 6, 6, 6, -128, 7, 7, 7);
    let m2 = i8x16(
        -128, 8, 8, 8, -128, 9, 9, 9, -128, 10, 10, 10, -128, 11, 11, 11,
    );
    let m3 = i8x16(
        -128, 12, 12, 12, -128, 13, 13, 13, -128, 14, 14, 14, -128, 15, 15, 15,
    );
    let masks = [m0, m1, m2, m3];
    let alpha = u32x4_splat(0x000000FF);
    let npx = src.len().min(dst.len() / 4);
    let (s_chunks, s_rem) = src[..npx].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 4].as_chunks_mut::<64>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let grays = v128_load(s);
        let d4 = d.as_chunks_mut::<16>().0;
        for (j, out) in d4.iter_mut().enumerate() {
            v128_store(out, v128_or(i8x16_swizzle(grays, masks[j]), alpha));
        }
    }
    for (&v, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
        *d = [0xFF, v, v, v];
    }
}

#[rite]
pub(super) fn gray_alpha_to_4bpp_alpha_first_row_wasm128(
    _token: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
) {
    let m0 = i8x16(1, 0, 0, 0, 3, 2, 2, 2, 5, 4, 4, 4, 7, 6, 6, 6);
    let m1 = i8x16(9, 8, 8, 8, 11, 10, 10, 10, 13, 12, 12, 12, 15, 14, 14, 14);
    let npx = (src.len() / 2).min(dst.len() / 4);
    let (s_chunks, s_rem) = src[..npx * 2].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 4].as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let gas = v128_load(s);
        let [d0, d1] = d.as_chunks_mut::<16>().0 else {
            unreachable!()
        };
        v128_store(d0, i8x16_swizzle(gas, m0));
        v128_store(d1, i8x16_swizzle(gas, m1));
    }
    for (ga, d) in s_rem
        .as_chunks::<2>()
        .0
        .iter()
        .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        *d = [ga[1], ga[0], ga[0], ga[0]];
    }
}

// ===========================================================================
// WASM arcane contiguous wrappers
// ===========================================================================

#[arcane]
pub(super) fn swap_br_impl_wasm128(t: Wasm128Token, b: &mut [u8]) {
    swap_br_row_wasm128(t, b);
}
#[arcane]
pub(super) fn copy_swap_br_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    copy_swap_br_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn fill_alpha_impl_wasm128(t: Wasm128Token, b: &mut [u8]) {
    fill_alpha_row_wasm128(t, b);
}
#[arcane]
pub(super) fn rgb_to_bgra_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    rgb_to_bgra_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn rgb_to_rgba_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    rgb_to_rgba_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn gray_to_4bpp_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    gray_to_4bpp_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    gray_alpha_to_4bpp_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn swap_bgr_impl_wasm128(t: Wasm128Token, b: &mut [u8]) {
    swap_bgr_row_wasm128(t, b);
}
#[arcane]
pub(super) fn copy_swap_bgr_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    copy_swap_bgr_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn rgba_to_rgb_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    rgba_to_rgb_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn bgra_to_rgb_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    bgra_to_rgb_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn rotate_left_impl_wasm128(t: Wasm128Token, b: &mut [u8]) {
    rotate_left_row_wasm128(t, b);
}
#[arcane]
pub(super) fn copy_rotate_left_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    copy_rotate_left_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn rotate_right_impl_wasm128(t: Wasm128Token, b: &mut [u8]) {
    rotate_right_row_wasm128(t, b);
}
#[arcane]
pub(super) fn copy_rotate_right_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    copy_rotate_right_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn reverse_4bpp_impl_wasm128(t: Wasm128Token, b: &mut [u8]) {
    reverse_4bpp_row_wasm128(t, b);
}
#[arcane]
pub(super) fn copy_reverse_4bpp_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    copy_reverse_4bpp_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn fill_alpha_first_impl_wasm128(t: Wasm128Token, b: &mut [u8]) {
    fill_alpha_first_row_wasm128(t, b);
}
#[arcane]
pub(super) fn rgb_to_argb_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    rgb_to_argb_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn rgb_to_abgr_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    rgb_to_abgr_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn argb_to_rgb_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    argb_to_rgb_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn argb_to_bgr_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    argb_to_bgr_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn gray_to_4bpp_alpha_first_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    gray_to_4bpp_alpha_first_row_wasm128(t, s, d);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_alpha_first_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    gray_alpha_to_4bpp_alpha_first_row_wasm128(t, s, d);
}

// ===========================================================================
// WASM arcane strided wrappers
// ===========================================================================

#[arcane]
pub(super) fn swap_br_strided_wasm128(
    t: Wasm128Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    let mask = i8x16(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    shuffle_4bpp_inplace_strided_wasm128(t, buf, w, h, stride, mask);
}
#[arcane]
pub(super) fn copy_swap_br_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    let mask = i8x16(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    shuffle_4bpp_copy_strided_wasm128(t, src, dst, w, h, ss, ds, mask);
}
#[arcane]
pub(super) fn fill_alpha_strided_wasm128(
    t: Wasm128Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    or_4bpp_inplace_strided_wasm128(t, buf, w, h, stride, 0xFF00_0000);
}
#[arcane]
pub(super) fn rgb_to_bgra_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(rgb_to_bgra_row_wasm128, t, src, dst, w, h, ss, ds, 3, 4);
}
#[arcane]
pub(super) fn rgb_to_rgba_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(rgb_to_rgba_row_wasm128, t, src, dst, w, h, ss, ds, 3, 4);
}
#[arcane]
pub(super) fn gray_to_4bpp_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(gray_to_4bpp_row_wasm128, t, src, dst, w, h, ss, ds, 1, 4);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(
        gray_alpha_to_4bpp_row_wasm128,
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        2,
        4
    );
}
#[arcane]
pub(super) fn swap_bgr_strided_wasm128(
    t: Wasm128Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(swap_bgr_row_wasm128, t, buf, w, h, stride, 3);
}
#[arcane]
pub(super) fn copy_swap_bgr_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(copy_swap_bgr_row_wasm128, t, src, dst, w, h, ss, ds, 3, 3);
}
#[arcane]
pub(super) fn rgba_to_rgb_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(rgba_to_rgb_row_wasm128, t, src, dst, w, h, ss, ds, 4, 3);
}
#[arcane]
pub(super) fn bgra_to_rgb_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(bgra_to_rgb_row_wasm128, t, src, dst, w, h, ss, ds, 4, 3);
}
#[arcane]
pub(super) fn rotate_left_strided_wasm128(
    t: Wasm128Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    let mask = i8x16(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);
    shuffle_4bpp_inplace_strided_wasm128(t, buf, w, h, stride, mask);
}
#[arcane]
pub(super) fn copy_rotate_left_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    let mask = i8x16(1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12);
    shuffle_4bpp_copy_strided_wasm128(t, src, dst, w, h, ss, ds, mask);
}
#[arcane]
pub(super) fn rotate_right_strided_wasm128(
    t: Wasm128Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    let mask = i8x16(3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14);
    shuffle_4bpp_inplace_strided_wasm128(t, buf, w, h, stride, mask);
}
#[arcane]
pub(super) fn copy_rotate_right_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    let mask = i8x16(3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14);
    shuffle_4bpp_copy_strided_wasm128(t, src, dst, w, h, ss, ds, mask);
}
#[arcane]
pub(super) fn reverse_4bpp_strided_wasm128(
    t: Wasm128Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    let mask = i8x16(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    shuffle_4bpp_inplace_strided_wasm128(t, buf, w, h, stride, mask);
}
#[arcane]
pub(super) fn copy_reverse_4bpp_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    let mask = i8x16(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    shuffle_4bpp_copy_strided_wasm128(t, src, dst, w, h, ss, ds, mask);
}
#[arcane]
pub(super) fn fill_alpha_first_strided_wasm128(
    t: Wasm128Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    or_4bpp_inplace_strided_wasm128(t, buf, w, h, stride, 0x0000_00FF);
}
#[arcane]
pub(super) fn rgb_to_argb_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(rgb_to_argb_row_wasm128, t, src, dst, w, h, ss, ds, 3, 4);
}
#[arcane]
pub(super) fn rgb_to_abgr_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(rgb_to_abgr_row_wasm128, t, src, dst, w, h, ss, ds, 3, 4);
}
#[arcane]
pub(super) fn argb_to_rgb_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(argb_to_rgb_row_wasm128, t, src, dst, w, h, ss, ds, 4, 3);
}
#[arcane]
pub(super) fn argb_to_bgr_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(argb_to_bgr_row_wasm128, t, src, dst, w, h, ss, ds, 4, 3);
}
#[arcane]
pub(super) fn gray_to_4bpp_alpha_first_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(
        gray_to_4bpp_alpha_first_row_wasm128,
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        1,
        4
    );
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_alpha_first_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(
        gray_alpha_to_4bpp_alpha_first_row_wasm128,
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        2,
        4
    );
}
