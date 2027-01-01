use archmage::prelude::*;

// ===========================================================================
// WASM SIMD128 — shared 4bpp kernels & rite row implementations
// ===========================================================================

#[rite]
fn shuffle_4bpp_inplace_row_wasm128(_token: Wasm128Token, row: &mut [u8], mask: v128) {
    let (chunks64, rem64) = row.as_chunks_mut::<64>();
    for chunk in chunks64 {
        let [c0, c1, c2, c3] = chunk.as_chunks_mut::<16>().0 else {
            unreachable!()
        };
        let v0 = v128_load(c0);
        let v1 = v128_load(c1);
        let v2 = v128_load(c2);
        let v3 = v128_load(c3);
        v128_store(c0, i8x16_swizzle(v0, mask));
        v128_store(c1, i8x16_swizzle(v1, mask));
        v128_store(c2, i8x16_swizzle(v2, mask));
        v128_store(c3, i8x16_swizzle(v3, mask));
    }
    let (chunks, rem) = rem64.as_chunks_mut::<16>();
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
    let (s64, s_rem64) = src[..n].as_chunks::<64>();
    let (d64, d_rem64) = dst[..n].as_chunks_mut::<64>();
    for (s, d) in s64.iter().zip(d64.iter_mut()) {
        let [s0, s1, s2, s3] = s.as_chunks::<16>().0 else {
            unreachable!()
        };
        let [d0, d1, d2, d3] = d.as_chunks_mut::<16>().0 else {
            unreachable!()
        };
        let v0 = v128_load(s0);
        let v1 = v128_load(s1);
        let v2 = v128_load(s2);
        let v3 = v128_load(s3);
        v128_store(d0, i8x16_swizzle(v0, mask));
        v128_store(d1, i8x16_swizzle(v1, mask));
        v128_store(d2, i8x16_swizzle(v2, mask));
        v128_store(d3, i8x16_swizzle(v3, mask));
    }
    let (s_chunks, s_rem) = s_rem64.as_chunks::<16>();
    let (d_chunks, d_rem) = d_rem64.as_chunks_mut::<16>();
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
fn expand_rgb_3to4_16_wasm128(
    _token: Wasm128Token,
    s48: &[u8; 48],
    d64: &mut [u8; 64],
    shuf: v128,
    shuf_hi4: v128,
    alpha: v128,
) {
    let s0: &[u8; 16] = s48[0..16].try_into().unwrap();
    let s1: &[u8; 16] = s48[12..28].try_into().unwrap();
    let s2: &[u8; 16] = s48[24..40].try_into().unwrap();
    let s3: &[u8; 16] = s48[32..48].try_into().unwrap();
    let [d0, d1, d2, d3] = d64.as_chunks_mut::<16>().0 else {
        unreachable!()
    };
    v128_store(d0, v128_or(i8x16_swizzle(v128_load(s0), shuf), alpha));
    v128_store(d1, v128_or(i8x16_swizzle(v128_load(s1), shuf), alpha));
    v128_store(d2, v128_or(i8x16_swizzle(v128_load(s2), shuf), alpha));
    v128_store(d3, v128_or(i8x16_swizzle(v128_load(s3), shuf_hi4), alpha));
}

#[rite]
fn expand_rgb_3to4_row_wasm128(
    token: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    shuf: v128,
    alpha_u32: u32,
) {
    let alpha = u32x4_splat(alpha_u32);
    let npx = (src.len() / 3).min(dst.len() / 4);
    if let Some(tail) = npx.checked_sub(16) {
        let shuf_hi4 = i8x16_add(shuf, i8x16_splat(4));
        let (s48, _) = src[..npx * 3].as_chunks::<48>();
        let (d64, _) = dst[..npx * 4].as_chunks_mut::<64>();
        let blocks = s48.len().min(d64.len());
        for (s, d) in s48.iter().zip(d64.iter_mut()) {
            expand_rgb_3to4_16_wasm128(token, s, d, shuf, shuf_hi4, alpha);
        }
        if blocks * 16 < npx
            && let (Some(sl), Some(dl)) = (
                src.get(tail * 3..).and_then(|r| r.first_chunk::<48>()),
                dst.get_mut(tail * 4..)
                    .and_then(|r| r.first_chunk_mut::<64>()),
            )
        {
            expand_rgb_3to4_16_wasm128(token, sl, dl, shuf, shuf_hi4, alpha);
        }
    } else {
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
        if let (Some(sr), Some(dr)) = (src.get(is..), dst.get_mut(id..)) {
            for (s, d) in sr
                .as_chunks::<3>()
                .0
                .iter()
                .zip(dr.as_chunks_mut::<4>().0.iter_mut())
                .take(5)
            {
                let px3 = s[0] as u32 | ((s[1] as u32) << 8) | ((s[2] as u32) << 16);
                let out = v128_or(i8x16_swizzle(u32x4_splat(px3), shuf), alpha);
                *d = u32x4_extract_lane::<0>(out).to_le_bytes();
            }
        }
    }
}

#[target_feature(enable = "simd128")]
#[inline(never)]
fn expand_rgb_3to4_wasm128(
    token: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    shuf: v128,
    alpha_u32: u32,
) {
    expand_rgb_3to4_row_wasm128(token, src, dst, shuf, alpha_u32);
}

#[target_feature(enable = "simd128")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn expand_rgb_3to4_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    shuf: v128,
    alpha_u32: u32,
) {
    strided_copy!(
        |tok, sr, dr| expand_rgb_3to4_row_wasm128(tok, sr, dr, shuf, alpha_u32),
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        3,
        4
    );
}

#[rite]
fn strip_4to3_16_wasm128(_token: Wasm128Token, s64: &[u8; 64], d48: &mut [u8; 48], mask: v128) {
    let [s0, s1, s2, s3] = s64.as_chunks::<16>().0 else {
        unreachable!()
    };
    let r0 = i8x16_swizzle(v128_load(s0), mask);
    let r1 = i8x16_swizzle(v128_load(s1), mask);
    let r2 = i8x16_swizzle(v128_load(s2), mask);
    let r3 = i8x16_swizzle(v128_load(s3), mask);
    let d0: &mut [u8; 16] = (&mut d48[0..16]).try_into().unwrap();
    v128_store(d0, r0);
    let d1: &mut [u8; 16] = (&mut d48[12..28]).try_into().unwrap();
    v128_store(d1, r1);
    let d2: &mut [u8; 16] = (&mut d48[24..40]).try_into().unwrap();
    v128_store(d2, r2);
    d48[36..44].copy_from_slice(&u64x2_extract_lane::<0>(r3).to_le_bytes());
    d48[44..48].copy_from_slice(&u32x4_extract_lane::<2>(r3).to_le_bytes());
}

#[rite]
fn strip_4to3_row_wasm128(token: Wasm128Token, src: &[u8], dst: &mut [u8], mask: v128) {
    let npx = (src.len() / 4).min(dst.len() / 3);
    if let Some(tail) = npx.checked_sub(16) {
        let (s64, _) = src[..npx * 4].as_chunks::<64>();
        let (d48, _) = dst[..npx * 3].as_chunks_mut::<48>();
        let blocks = s64.len().min(d48.len());
        for (s, d) in s64.iter().zip(d48.iter_mut()) {
            strip_4to3_16_wasm128(token, s, d, mask);
        }
        if blocks * 16 < npx
            && let (Some(sl), Some(dl)) = (
                src.get(tail * 4..).and_then(|r| r.first_chunk::<64>()),
                dst.get_mut(tail * 3..)
                    .and_then(|r| r.first_chunk_mut::<48>()),
            )
        {
            strip_4to3_16_wasm128(token, sl, dl, mask);
        }
    } else {
        let (s16, s_rem) = src[..npx * 4].as_chunks::<16>();
        let (d12, d_rem) = dst[..npx * 3].as_chunks_mut::<12>();
        for (s, d) in s16.iter().zip(d12.iter_mut()) {
            let r = i8x16_swizzle(v128_load(s), mask);
            d[0..8].copy_from_slice(&u64x2_extract_lane::<0>(r).to_le_bytes());
            d[8..12].copy_from_slice(&u32x4_extract_lane::<2>(r).to_le_bytes());
        }
        for (s, d) in s_rem
            .as_chunks::<4>()
            .0
            .iter()
            .zip(d_rem.as_chunks_mut::<3>().0.iter_mut())
            .take(3)
        {
            let out =
                u32x4_extract_lane::<0>(i8x16_swizzle(u32x4_splat(u32::from_le_bytes(*s)), mask))
                    .to_le_bytes();
            *d = [out[0], out[1], out[2]];
        }
    }
}

#[target_feature(enable = "simd128")]
#[inline(never)]
fn strip_4to3_wasm128(token: Wasm128Token, src: &[u8], dst: &mut [u8], mask: v128) {
    strip_4to3_row_wasm128(token, src, dst, mask);
}

#[target_feature(enable = "simd128")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn strip_4to3_strided_wasm128(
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
        |tok, sr, dr| strip_4to3_row_wasm128(tok, sr, dr, mask),
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        4,
        3
    );
}

#[rite]
fn gray_to_4bpp_shared_row_wasm128(
    _token: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    m0: v128,
    alpha_u32: u32,
) {
    let m1 = i8x16_add(m0, i8x16_splat(4));
    let m2 = i8x16_add(m0, i8x16_splat(8));
    let m3 = i8x16_add(m0, i8x16_splat(12));
    let alpha = u32x4_splat(alpha_u32);
    let npx = src.len().min(dst.len() / 4);
    let (s_chunks, s_rem) = src[..npx].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 4].as_chunks_mut::<64>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let grays = v128_load(s);
        let [d0, d1, d2, d3] = d.as_chunks_mut::<16>().0 else {
            unreachable!()
        };
        v128_store(d0, v128_or(i8x16_swizzle(grays, m0), alpha));
        v128_store(d1, v128_or(i8x16_swizzle(grays, m1), alpha));
        v128_store(d2, v128_or(i8x16_swizzle(grays, m2), alpha));
        v128_store(d3, v128_or(i8x16_swizzle(grays, m3), alpha));
    }
    let s_rem = &s_rem[..s_rem.len() & 15];
    for (&v, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
        *d = ((v as u32).wrapping_mul(0x0101_0101) | alpha_u32).to_le_bytes();
    }
}

#[target_feature(enable = "simd128")]
#[inline(never)]
fn gray_to_4bpp_shared_wasm128(
    token: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    m0: v128,
    alpha_u32: u32,
) {
    gray_to_4bpp_shared_row_wasm128(token, src, dst, m0, alpha_u32);
}

#[target_feature(enable = "simd128")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gray_to_4bpp_shared_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    m0: v128,
    alpha_u32: u32,
) {
    strided_copy!(
        |tok, sr, dr| gray_to_4bpp_shared_row_wasm128(tok, sr, dr, m0, alpha_u32),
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

#[rite]
fn gray_alpha_to_4bpp_shared_row_wasm128(
    _token: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    m0: v128,
) {
    let m1 = i8x16_add(m0, i8x16_splat(8));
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
    let s_rem = &s_rem[..s_rem.len() & 14];
    for (ga, d) in s_rem
        .as_chunks::<2>()
        .0
        .iter()
        .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        let ga16 = ga[0] as u32 | ((ga[1] as u32) << 8);
        let out = i8x16_swizzle(u32x4_splat(ga16), m0);
        *d = u32x4_extract_lane::<0>(out).to_le_bytes();
    }
}

#[target_feature(enable = "simd128")]
#[inline(never)]
fn gray_alpha_to_4bpp_shared_wasm128(token: Wasm128Token, src: &[u8], dst: &mut [u8], m0: v128) {
    gray_alpha_to_4bpp_shared_row_wasm128(token, src, dst, m0);
}

#[target_feature(enable = "simd128")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gray_alpha_to_4bpp_shared_strided_wasm128(
    t: Wasm128Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    m0: v128,
) {
    strided_copy!(
        |tok, sr, dr| gray_alpha_to_4bpp_shared_row_wasm128(tok, sr, dr, m0),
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
    let shuf = i8x16(2, 1, 0, -128, 5, 4, 3, -128, 8, 7, 6, -128, 11, 10, 9, -128);
    expand_rgb_3to4_wasm128(t, s, d, shuf, 0xFF00_0000);
}
#[arcane]
pub(super) fn rgb_to_rgba_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    let shuf = i8x16(0, 1, 2, -128, 3, 4, 5, -128, 6, 7, 8, -128, 9, 10, 11, -128);
    expand_rgb_3to4_wasm128(t, s, d, shuf, 0xFF00_0000);
}
#[arcane]
pub(super) fn gray_to_4bpp_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    let m0 = i8x16(0, 0, 0, -128, 1, 1, 1, -128, 2, 2, 2, -128, 3, 3, 3, -128);
    gray_to_4bpp_shared_wasm128(t, s, d, m0, 0xFF00_0000);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    let m0 = i8x16(0, 0, 0, 1, 2, 2, 2, 3, 4, 4, 4, 5, 6, 6, 6, 7);
    gray_alpha_to_4bpp_shared_wasm128(t, s, d, m0);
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
    let mask = i8x16(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    strip_4to3_wasm128(t, s, d, mask);
}
#[arcane]
pub(super) fn bgra_to_rgb_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    let mask = i8x16(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
    strip_4to3_wasm128(t, s, d, mask);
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
    let shuf = i8x16(-128, 0, 1, 2, -128, 3, 4, 5, -128, 6, 7, 8, -128, 9, 10, 11);
    expand_rgb_3to4_wasm128(t, s, d, shuf, 0x0000_00FF);
}
#[arcane]
pub(super) fn rgb_to_abgr_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    let shuf = i8x16(-128, 2, 1, 0, -128, 5, 4, 3, -128, 8, 7, 6, -128, 11, 10, 9);
    expand_rgb_3to4_wasm128(t, s, d, shuf, 0x0000_00FF);
}
#[arcane]
pub(super) fn argb_to_rgb_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    let mask = i8x16(1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, -1, -1, -1, -1);
    strip_4to3_wasm128(t, s, d, mask);
}
#[arcane]
pub(super) fn argb_to_bgr_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    let mask = i8x16(3, 2, 1, 7, 6, 5, 11, 10, 9, 15, 14, 13, -1, -1, -1, -1);
    strip_4to3_wasm128(t, s, d, mask);
}
#[arcane]
pub(super) fn gray_to_4bpp_alpha_first_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    let m0 = i8x16(-128, 0, 0, 0, -128, 1, 1, 1, -128, 2, 2, 2, -128, 3, 3, 3);
    gray_to_4bpp_shared_wasm128(t, s, d, m0, 0x0000_00FF);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_alpha_first_impl_wasm128(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
    let m0 = i8x16(1, 0, 0, 0, 3, 2, 2, 2, 5, 4, 4, 4, 7, 6, 6, 6);
    gray_alpha_to_4bpp_shared_wasm128(t, s, d, m0);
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
    let shuf = i8x16(2, 1, 0, -128, 5, 4, 3, -128, 8, 7, 6, -128, 11, 10, 9, -128);
    expand_rgb_3to4_strided_wasm128(t, src, dst, w, h, ss, ds, shuf, 0xFF00_0000);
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
    let shuf = i8x16(0, 1, 2, -128, 3, 4, 5, -128, 6, 7, 8, -128, 9, 10, 11, -128);
    expand_rgb_3to4_strided_wasm128(t, src, dst, w, h, ss, ds, shuf, 0xFF00_0000);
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
    let m0 = i8x16(0, 0, 0, -128, 1, 1, 1, -128, 2, 2, 2, -128, 3, 3, 3, -128);
    gray_to_4bpp_shared_strided_wasm128(t, src, dst, w, h, ss, ds, m0, 0xFF00_0000);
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
    let m0 = i8x16(0, 0, 0, 1, 2, 2, 2, 3, 4, 4, 4, 5, 6, 6, 6, 7);
    gray_alpha_to_4bpp_shared_strided_wasm128(t, src, dst, w, h, ss, ds, m0);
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
    let mask = i8x16(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    strip_4to3_strided_wasm128(t, src, dst, w, h, ss, ds, mask);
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
    let mask = i8x16(2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
    strip_4to3_strided_wasm128(t, src, dst, w, h, ss, ds, mask);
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
    let shuf = i8x16(-128, 0, 1, 2, -128, 3, 4, 5, -128, 6, 7, 8, -128, 9, 10, 11);
    expand_rgb_3to4_strided_wasm128(t, src, dst, w, h, ss, ds, shuf, 0x0000_00FF);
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
    let shuf = i8x16(-128, 2, 1, 0, -128, 5, 4, 3, -128, 8, 7, 6, -128, 11, 10, 9);
    expand_rgb_3to4_strided_wasm128(t, src, dst, w, h, ss, ds, shuf, 0x0000_00FF);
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
    let mask = i8x16(1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, -1, -1, -1, -1);
    strip_4to3_strided_wasm128(t, src, dst, w, h, ss, ds, mask);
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
    let mask = i8x16(3, 2, 1, 7, 6, 5, 11, 10, 9, 15, 14, 13, -1, -1, -1, -1);
    strip_4to3_strided_wasm128(t, src, dst, w, h, ss, ds, mask);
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
    let m0 = i8x16(-128, 0, 0, 0, -128, 1, 1, 1, -128, 2, 2, 2, -128, 3, 3, 3);
    gray_to_4bpp_shared_strided_wasm128(t, src, dst, w, h, ss, ds, m0, 0x0000_00FF);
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
    let m0 = i8x16(1, 0, 0, 0, 3, 2, 2, 2, 5, 4, 4, 4, 7, 6, 6, 6);
    gray_alpha_to_4bpp_shared_strided_wasm128(t, src, dst, w, h, ss, ds, m0);
}

// ===========================================================================
// WASM SIMD128 — gray layout and integer depth conversions
// ===========================================================================

mod sample_ops {
    use archmage::prelude::*;

    #[target_feature(enable = "simd128")]
    #[inline(never)]
    pub(in crate::bytes) fn gray_to_rgb_row_wasm128(_t: Wasm128Token, src: &[u8], dst: &mut [u8]) {
        let m0 = i8x16(0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5);
        let m1 = i8x16(5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10);
        let m2 = i8x16(
            10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15,
        );
        let n = src.len().min(dst.len() / 3);
        let (s16, s_rem) = src[..n].as_chunks::<16>();
        let (d48, d_rem) = dst[..n * 3].as_chunks_mut::<48>();
        for (s, d) in s16.iter().zip(d48.iter_mut()) {
            let g = v128_load(s);
            let [d0, d1, d2] = d.as_chunks_mut::<16>().0 else {
                unreachable!()
            };
            v128_store(d0, i8x16_swizzle(g, m0));
            v128_store(d1, i8x16_swizzle(g, m1));
            v128_store(d2, i8x16_swizzle(g, m2));
        }
        let s_rem = &s_rem[..s_rem.len() & 15];
        for (&g, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<3>().0.iter_mut()) {
            *d = [g, g, g];
        }
    }

    #[target_feature(enable = "simd128")]
    #[inline(never)]
    pub(in crate::bytes) fn gray_alpha_to_rgb_row_wasm128(
        _t: Wasm128Token,
        src: &[u8],
        dst: &mut [u8],
    ) {
        let m0 = i8x16(0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5);
        let m1 = i8x16(5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10);
        let m2 = i8x16(
            10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15,
        );
        let n = (src.len() / 2).min(dst.len() / 3);
        let (s32, s_rem) = src[..n * 2].as_chunks::<32>();
        let (d48, d_rem) = dst[..n * 3].as_chunks_mut::<48>();
        for (s, d) in s32.iter().zip(d48.iter_mut()) {
            let [s0, s1] = s.as_chunks::<16>().0 else {
                unreachable!()
            };
            let g = i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(
                v128_load(s0),
                v128_load(s1),
            );
            let [d0, d1, d2] = d.as_chunks_mut::<16>().0 else {
                unreachable!()
            };
            v128_store(d0, i8x16_swizzle(g, m0));
            v128_store(d1, i8x16_swizzle(g, m1));
            v128_store(d2, i8x16_swizzle(g, m2));
        }
        let s_rem = &s_rem[..s_rem.len() & 30];
        for (ga, d) in s_rem
            .as_chunks::<2>()
            .0
            .iter()
            .zip(d_rem.as_chunks_mut::<3>().0.iter_mut())
        {
            *d = [ga[0], ga[0], ga[0]];
        }
    }

    #[target_feature(enable = "simd128")]
    #[inline(never)]
    pub(in crate::bytes) fn gray_to_gray_alpha_row_wasm128(
        _t: Wasm128Token,
        src: &[u8],
        dst: &mut [u8],
    ) {
        let ff = u8x16_splat(255);
        let n = src.len().min(dst.len() / 2);
        let (s16, s_rem) = src[..n].as_chunks::<16>();
        let (d32, d_rem) = dst[..n * 2].as_chunks_mut::<32>();
        for (s, d) in s16.iter().zip(d32.iter_mut()) {
            let v = v128_load(s);
            let [d0, d1] = d.as_chunks_mut::<16>().0 else {
                unreachable!()
            };
            v128_store(
                d0,
                i8x16_shuffle::<0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23>(v, ff),
            );
            v128_store(
                d1,
                i8x16_shuffle::<8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31>(
                    v, ff,
                ),
            );
        }
        let s_rem = &s_rem[..s_rem.len() & 15];
        for (&g, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<2>().0.iter_mut()) {
            *d = [g, 255];
        }
    }

    #[target_feature(enable = "simd128")]
    #[inline(never)]
    pub(in crate::bytes) fn gray_alpha_to_gray_row_wasm128(
        _t: Wasm128Token,
        src: &[u8],
        dst: &mut [u8],
    ) {
        let n = (src.len() / 2).min(dst.len());
        let (s32, s_rem) = src[..n * 2].as_chunks::<32>();
        let (d16, d_rem) = dst[..n].as_chunks_mut::<16>();
        for (s, d) in s32.iter().zip(d16.iter_mut()) {
            let [s0, s1] = s.as_chunks::<16>().0 else {
                unreachable!()
            };
            let g = i8x16_shuffle::<0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30>(
                v128_load(s0),
                v128_load(s1),
            );
            v128_store(d, g);
        }
        let s_rem = &s_rem[..s_rem.len() & 30];
        for (ga, d) in s_rem.as_chunks::<2>().0.iter().zip(d_rem.iter_mut()) {
            *d = ga[0];
        }
    }

    /// u8 → u16 via byte duplication (`v * 257 == (v << 8) | v`). 16 elements/iter.
    #[target_feature(enable = "simd128")]
    #[inline(never)]
    pub(in crate::bytes) fn convert_u8_to_u16_row_wasm128(
        _t: Wasm128Token,
        src: &[u8],
        dst: &mut [u8],
    ) {
        let n = src.len().min(dst.len() / 2);
        let (s16, s_rem) = src[..n].as_chunks::<16>();
        let (d32, d_rem) = dst[..n * 2].as_chunks_mut::<32>();
        for (s, d) in s16.iter().zip(d32.iter_mut()) {
            let v = v128_load(s);
            let [d0, d1] = d.as_chunks_mut::<16>().0 else {
                unreachable!()
            };
            v128_store(
                d0,
                i8x16_shuffle::<0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7>(v, v),
            );
            v128_store(
                d1,
                i8x16_shuffle::<8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15>(v, v),
            );
        }
        let s_rem = &s_rem[..s_rem.len() & 15];
        for (&s, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<2>().0.iter_mut()) {
            *d = [s, s];
        }
    }

    /// u16 → u8 rounded to nearest: `t = v.saturating_add(128); (t - (t >> 8)) >> 8`
    /// (exact for all 65,536 u16 values). 16 elements/iter.
    #[target_feature(enable = "simd128")]
    #[inline(never)]
    pub(in crate::bytes) fn convert_u16_to_u8_row_wasm128(
        _t: Wasm128Token,
        src: &[u8],
        dst: &mut [u8],
    ) {
        let c128 = u16x8_splat(128);
        let n = (src.len() / 2).min(dst.len());
        let (s32, s_rem) = src[..n * 2].as_chunks::<32>();
        let (d16, d_rem) = dst[..n].as_chunks_mut::<16>();
        for (s, d) in s32.iter().zip(d16.iter_mut()) {
            let [s0, s1] = s.as_chunks::<16>().0 else {
                unreachable!()
            };
            let t0 = u16x8_add_sat(v128_load(s0), c128);
            let t1 = u16x8_add_sat(v128_load(s1), c128);
            let r0 = u16x8_shr(u16x8_sub(t0, u16x8_shr(t0, 8)), 8);
            let r1 = u16x8_shr(u16x8_sub(t1, u16x8_shr(t1, 8)), 8);
            v128_store(d, u8x16_narrow_i16x8(r0, r1));
        }
        let s_rem = &s_rem[..s_rem.len() & 30];
        for (s, d) in s_rem.as_chunks::<2>().0.iter().zip(d_rem.iter_mut()) {
            let v = u16::from_ne_bytes(*s);
            *d = ((v as u32 + 128) / 257) as u8;
        }
    }

    macro_rules! wasm_copy_impl {
        ($name:ident, $row:ident) => {
            #[arcane]
            pub(in crate::bytes) fn $name(t: Wasm128Token, s: &[u8], d: &mut [u8]) {
                $row(t, s, d);
            }
        };
    }

    wasm_copy_impl!(gray_to_rgb_impl_wasm128, gray_to_rgb_row_wasm128);
    wasm_copy_impl!(
        gray_alpha_to_rgb_impl_wasm128,
        gray_alpha_to_rgb_row_wasm128
    );
    wasm_copy_impl!(
        gray_to_gray_alpha_impl_wasm128,
        gray_to_gray_alpha_row_wasm128
    );
    wasm_copy_impl!(
        gray_alpha_to_gray_impl_wasm128,
        gray_alpha_to_gray_row_wasm128
    );
    wasm_copy_impl!(
        convert_u8_to_u16_impl_wasm128,
        convert_u8_to_u16_row_wasm128
    );
    wasm_copy_impl!(
        convert_u16_to_u8_impl_wasm128,
        convert_u16_to_u8_row_wasm128
    );

    macro_rules! wasm_copy_strided {
        ($name:ident, $row:ident, $sb:expr, $db:expr) => {
            #[arcane]
            pub(in crate::bytes) fn $name(
                t: Wasm128Token,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                strided_copy!($row, t, src, dst, w, h, ss, ds, $sb, $db);
            }
        };
    }

    wasm_copy_strided!(gray_to_rgb_strided_wasm128, gray_to_rgb_row_wasm128, 1, 3);
    wasm_copy_strided!(
        gray_alpha_to_rgb_strided_wasm128,
        gray_alpha_to_rgb_row_wasm128,
        2,
        3
    );
    wasm_copy_strided!(
        gray_to_gray_alpha_strided_wasm128,
        gray_to_gray_alpha_row_wasm128,
        1,
        2
    );
    wasm_copy_strided!(
        gray_alpha_to_gray_strided_wasm128,
        gray_alpha_to_gray_row_wasm128,
        2,
        1
    );
    wasm_copy_strided!(
        convert_u8_to_u16_strided_wasm128,
        convert_u8_to_u16_row_wasm128,
        1,
        2
    );
    wasm_copy_strided!(
        convert_u16_to_u8_strided_wasm128,
        convert_u16_to_u8_row_wasm128,
        2,
        1
    );
}

pub(super) use sample_ops::*;
