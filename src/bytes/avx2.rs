use archmage::prelude::*;

// ===========================================================================
// SIMD constants
// ===========================================================================

const BR_SHUF_MASK_AVX: [i8; 32] = [
    2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15, 2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14,
    13, 12, 15,
];

const ALPHA_FF_MASK_AVX: [i8; 32] = [
    0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0,
    0, 0, -1,
];

const GRAY_EXPAND_MASK_AVX: [i8; 32] = [
    0, 0, 0, -128, 1, 1, 1, -128, 2, 2, 2, -128, 3, 3, 3, -128, 4, 4, 4, -128, 5, 5, 5, -128, 6, 6,
    6, -128, 7, 7, 7, -128,
];

const GA_EXPAND_MASK_AVX: [i8; 32] = [
    0, 0, 0, 1, 2, 2, 2, 3, 4, 4, 4, 5, 6, 6, 6, 7, 8, 8, 8, 9, 10, 10, 10, 11, 12, 12, 12, 13, 14,
    14, 14, 15,
];

const RGB_TO_BGRA_SHUF_AVX: [i8; 32] = [
    2, 1, 0, -128, 5, 4, 3, -128, 8, 7, 6, -128, 11, 10, 9, -128, 2, 1, 0, -128, 5, 4, 3, -128, 8,
    7, 6, -128, 11, 10, 9, -128,
];

const RGB_TO_RGBA_SHUF_AVX: [i8; 32] = [
    0, 1, 2, -128, 3, 4, 5, -128, 6, 7, 8, -128, 9, 10, 11, -128, 0, 1, 2, -128, 3, 4, 5, -128, 6,
    7, 8, -128, 9, 10, 11, -128,
];

// Aligns 24 RGB bytes at offsets 0..24 of a 32B load into bytes 0..12 of each 128b lane.
const RGB_ALIGN_PERM_AVX: [i8; 32] = [
    0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0,
];

// Aligns 24 RGB bytes at offsets 8..32 of a 32B load (`s96[64..96]`) into bytes 0..12 of each lane.
const RGB_ALIGN_PERM_TAIL32_AVX: [i8; 32] = [
    2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0,
];

// Shifts lane-1 byte shuffle indices by +4 so `set_m128i(s[8..24], s[0..16])`
// expands 8 RGB pixels without a cross-lane `vpermd`.
const ADD_4_HI_LANE_AVX: [i8; 32] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
];

// 3bpp swap shuffle: reverse bytes 0↔2 in each 3-byte group (4 pixels per 16 bytes)
// Bytes 12-15 pass through unchanged — safe for in-place 16-byte stores advancing by 12.
const BGR_SWAP_SHUF_SSE: [i8; 16] = [2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 12, 13, 14, 15];

// RGBA→RGB shuffle: extract bytes 0,1,2 from each 4-byte pixel (4 pixels → 12 bytes)
const RGBA_TO_RGB_SHUF_AVX: [i8; 32] = [
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -128, -128, -128, -128, 0, 1, 2, 4, 5, 6, 8, 9, 10, 12,
    13, 14, -128, -128, -128, -128,
];

// BGRA→RGB shuffle: extract bytes 2,1,0 from each 4-byte pixel (swap + strip)
const BGRA_TO_RGB_SHUF_AVX: [i8; 32] = [
    2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -128, -128, -128, -128, 2, 1, 0, 6, 5, 4, 10, 9, 8, 14,
    13, 12, -128, -128, -128, -128,
];

// Pack permutation: merge 12 bytes from each 16-byte lane into contiguous 24 bytes
const PACK_3X4_PERM_AVX: [i8; 32] = [
    0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

// Rotate left by 1 byte per 4-byte pixel: [a,b,c,d]→[b,c,d,a]
const ROTATE_LEFT_SHUF_AVX: [i8; 32] = [
    1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12, 1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13,
    14, 15, 12,
];

// Rotate right by 1 byte per 4-byte pixel: [a,b,c,d]→[d,a,b,c]
const ROTATE_RIGHT_SHUF_AVX: [i8; 32] = [
    3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14, 3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15,
    12, 13, 14,
];

// Reverse each 4-byte pixel: [a,b,c,d]→[d,c,b,a]
const REVERSE_4BPP_SHUF_AVX: [i8; 32] = [
    3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15,
    14, 13, 12,
];

// Alpha-first mask: byte 0 of each 4-byte pixel = 0xFF
const ALPHA_FIRST_MASK_AVX: [i8; 32] = [
    -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, -1,
    0, 0, 0,
];

// RGB → ARGB: [0xFF, r, g, b] from packed RGB
const RGB_TO_ARGB_SHUF_AVX: [i8; 32] = [
    -128, 0, 1, 2, -128, 3, 4, 5, -128, 6, 7, 8, -128, 9, 10, 11, -128, 0, 1, 2, -128, 3, 4, 5,
    -128, 6, 7, 8, -128, 9, 10, 11,
];

// RGB → ABGR: [0xFF, b, g, r] from packed RGB
const RGB_TO_ABGR_SHUF_AVX: [i8; 32] = [
    -128, 2, 1, 0, -128, 5, 4, 3, -128, 8, 7, 6, -128, 11, 10, 9, -128, 2, 1, 0, -128, 5, 4, 3,
    -128, 8, 7, 6, -128, 11, 10, 9,
];

// ARGB → RGB: extract bytes 1,2,3 from each 4-byte pixel
const ARGB_TO_RGB_SHUF_AVX: [i8; 32] = [
    1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, -128, -128, -128, -128, 1, 2, 3, 5, 6, 7, 9, 10, 11,
    13, 14, 15, -128, -128, -128, -128,
];

// ARGB → BGR: extract bytes 3,2,1 from each 4-byte pixel (reverse of channels)
const ARGB_TO_BGR_SHUF_AVX: [i8; 32] = [
    3, 2, 1, 7, 6, 5, 11, 10, 9, 15, 14, 13, -128, -128, -128, -128, 3, 2, 1, 7, 6, 5, 11, 10, 9,
    15, 14, 13, -128, -128, -128, -128,
];

// Gray expand for alpha-first: [0xFF, g, g, g] from each gray byte
const GRAY_EXPAND_ALPHA_FIRST_MASK_AVX: [i8; 32] = [
    -128, 0, 0, 0, -128, 1, 1, 1, -128, 2, 2, 2, -128, 3, 3, 3, -128, 4, 4, 4, -128, 5, 5, 5, -128,
    6, 6, 6, -128, 7, 7, 7,
];

// GrayAlpha expand for alpha-first: [a, g, g, g] from [g, a] pairs
const GA_EXPAND_ALPHA_FIRST_MASK_AVX: [i8; 32] = [
    1, 0, 0, 0, 3, 2, 2, 2, 5, 4, 4, 4, 7, 6, 6, 6, 9, 8, 8, 8, 11, 10, 10, 10, 13, 12, 12, 12, 15,
    14, 14, 14,
];

// ===========================================================================
// x86-64 AVX2 — core rite row implementations
// ===========================================================================

#[rite]
fn shuffle_4bpp_inplace_row_v3(_token: X64V3Token, row: &mut [u8], shuf_tbl: &[i8; 32]) {
    let mask = _mm256_loadu_si256(shuf_tbl);
    let (chunks, rem) = row.as_chunks_mut::<32>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(chunk);
        _mm256_storeu_si256(chunk, _mm256_shuffle_epi8(v, mask));
    }
    let mask128 = _mm256_castsi256_si128(mask);
    for px in rem.as_chunks_mut::<4>().0 {
        let v = _mm_cvtsi32_si128(i32::from_ne_bytes(*px));
        *px = _mm_cvtsi128_si32(_mm_shuffle_epi8(v, mask128)).to_ne_bytes();
    }
}

#[arcane]
fn shuffle_4bpp_inplace_v3(token: X64V3Token, row: &mut [u8], shuf_tbl: &[i8; 32]) {
    shuffle_4bpp_inplace_row_v3(token, row, shuf_tbl);
}

#[arcane]
fn shuffle_4bpp_inplace_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
    shuf_tbl: &[i8; 32],
) {
    strided_inplace!(
        |tok, r| shuffle_4bpp_inplace_row_v3(tok, r, shuf_tbl),
        t,
        buf,
        w,
        h,
        stride,
        4
    );
}

#[rite]
fn shuffle_4bpp_copy_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8], shuf_tbl: &[i8; 32]) {
    let mask = _mm256_loadu_si256(shuf_tbl);
    let n = src.len().min(dst.len());
    let (s128, s_mid) = src[..n].as_chunks::<128>();
    let (d128, d_mid) = dst[..n].as_chunks_mut::<128>();
    for (s, d) in s128.iter().zip(d128.iter_mut()) {
        let [s0, s1, s2, s3] = s.as_chunks::<32>().0 else {
            unreachable!()
        };
        let [d0, d1, d2, d3] = d.as_chunks_mut::<32>().0 else {
            unreachable!()
        };
        let v0 = _mm256_shuffle_epi8(_mm256_loadu_si256(s0), mask);
        let v1 = _mm256_shuffle_epi8(_mm256_loadu_si256(s1), mask);
        let v2 = _mm256_shuffle_epi8(_mm256_loadu_si256(s2), mask);
        let v3 = _mm256_shuffle_epi8(_mm256_loadu_si256(s3), mask);
        _mm256_storeu_si256(d0, v0);
        _mm256_storeu_si256(d1, v1);
        _mm256_storeu_si256(d2, v2);
        _mm256_storeu_si256(d3, v3);
    }
    let (s_chunks, s_rem) = s_mid.as_chunks::<32>();
    let (d_chunks, d_rem) = d_mid.as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        _mm256_storeu_si256(d, _mm256_shuffle_epi8(v, mask));
    }
    let mask128 = _mm256_castsi256_si128(mask);
    for (s, d) in s_rem
        .as_chunks::<4>()
        .0
        .iter()
        .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        let v = _mm_cvtsi32_si128(i32::from_ne_bytes(*s));
        *d = _mm_cvtsi128_si32(_mm_shuffle_epi8(v, mask128)).to_ne_bytes();
    }
}

#[arcane]
fn shuffle_4bpp_copy_v3(token: X64V3Token, src: &[u8], dst: &mut [u8], shuf_tbl: &[i8; 32]) {
    shuffle_4bpp_copy_row_v3(token, src, dst, shuf_tbl);
}

#[arcane]
#[allow(clippy::too_many_arguments)]
fn shuffle_4bpp_copy_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    shuf_tbl: &[i8; 32],
) {
    strided_copy!(
        |tok, sr, dr| shuffle_4bpp_copy_row_v3(tok, sr, dr, shuf_tbl),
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
fn or_4bpp_inplace_row_v3(_token: X64V3Token, row: &mut [u8], or_tbl: &[i8; 32]) {
    let alpha = _mm256_loadu_si256(or_tbl);
    let (chunks, rem) = row.as_chunks_mut::<32>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(chunk);
        _mm256_storeu_si256(chunk, _mm256_or_si256(v, alpha));
    }
    let alpha32 = _mm_cvtsi128_si32(_mm256_castsi256_si128(alpha)) as u32;
    for px in rem.as_chunks_mut::<4>().0 {
        *px = (u32::from_ne_bytes(*px) | alpha32).to_ne_bytes();
    }
}

#[arcane]
fn or_4bpp_inplace_v3(token: X64V3Token, row: &mut [u8], or_tbl: &[i8; 32]) {
    or_4bpp_inplace_row_v3(token, row, or_tbl);
}

#[arcane]
fn or_4bpp_inplace_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
    or_tbl: &[i8; 32],
) {
    strided_inplace!(
        |tok, r| or_4bpp_inplace_row_v3(tok, r, or_tbl),
        t,
        buf,
        w,
        h,
        stride,
        4
    );
}

#[rite]
fn expand_rgb_3to4_row_v3(
    _token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    shuf_tbl: &[i8; 32],
    alpha_tbl: &[i8; 32],
) {
    let shuf = _mm256_loadu_si256(shuf_tbl);
    let alpha = _mm256_loadu_si256(alpha_tbl);
    let npx = (src.len() / 3).min(dst.len() / 4);

    if let Some(tail_px) = npx.checked_sub(8) {
        let mut done8 = 0usize;
        if npx >= 32 {
            let perm0 = _mm256_loadu_si256(&RGB_ALIGN_PERM_AVX);
            let perm3 = _mm256_loadu_si256(&RGB_ALIGN_PERM_TAIL32_AVX);
            let (s96, _) = src.as_chunks::<96>();
            let (d128, _) = dst.as_chunks_mut::<128>();
            let quad_blocks = s96.len().min(d128.len());
            for (s, d) in s96.iter().zip(d128.iter_mut()) {
                let s0: &[u8; 32] = s[0..32].try_into().unwrap();
                let s1: &[u8; 32] = s[24..56].try_into().unwrap();
                let s2: &[u8; 32] = s[48..80].try_into().unwrap();
                let s3: &[u8; 32] = s[64..96].try_into().unwrap();
                let [d0, d1, d2, d3] = d.as_chunks_mut::<32>().0 else {
                    unreachable!()
                };

                let r0 = _mm256_or_si256(
                    _mm256_shuffle_epi8(
                        _mm256_permutevar8x32_epi32(_mm256_loadu_si256(s0), perm0),
                        shuf,
                    ),
                    alpha,
                );
                let r1 = _mm256_or_si256(
                    _mm256_shuffle_epi8(
                        _mm256_permutevar8x32_epi32(_mm256_loadu_si256(s1), perm0),
                        shuf,
                    ),
                    alpha,
                );
                let r2 = _mm256_or_si256(
                    _mm256_shuffle_epi8(
                        _mm256_permutevar8x32_epi32(_mm256_loadu_si256(s2), perm0),
                        shuf,
                    ),
                    alpha,
                );
                let r3 = _mm256_or_si256(
                    _mm256_shuffle_epi8(
                        _mm256_permutevar8x32_epi32(_mm256_loadu_si256(s3), perm3),
                        shuf,
                    ),
                    alpha,
                );
                _mm256_storeu_si256(d0, r0);
                _mm256_storeu_si256(d1, r1);
                _mm256_storeu_si256(d2, r2);
                _mm256_storeu_si256(d3, r3);
            }
            done8 = quad_blocks * 4;
        }

        let shuf24 = _mm256_add_epi8(shuf, _mm256_loadu_si256(&ADD_4_HI_LANE_AVX));
        if let (Some(sr), Some(dr)) = (src.get(done8 * 24..), dst.get_mut(done8 * 32..)) {
            let (s24, _) = sr.as_chunks::<24>();
            let (d32, _) = dr.as_chunks_mut::<32>();
            for (s, d) in s24.iter().zip(d32.iter_mut()).take(3) {
                let lo = _mm_loadu_si128(s.first_chunk::<16>().unwrap());
                let hi = _mm_loadu_si128(s.last_chunk::<16>().unwrap());
                let out =
                    _mm256_or_si256(_mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), shuf24), alpha);
                _mm256_storeu_si256(d, out);
                done8 += 1;
            }
        }

        if done8 * 8 < npx {
            if let (Some(sl), Some(dl)) = (
                src.get(tail_px * 3..).and_then(|r| r.first_chunk::<24>()),
                dst.get_mut(tail_px * 4..)
                    .and_then(|r| r.first_chunk_mut::<32>()),
            ) {
                let lo = _mm_loadu_si128(sl.first_chunk::<16>().unwrap());
                let hi = _mm_loadu_si128(sl.last_chunk::<16>().unwrap());
                let out =
                    _mm256_or_si256(_mm256_shuffle_epi8(_mm256_set_m128i(hi, lo), shuf24), alpha);
                _mm256_storeu_si256(dl, out);
            }
        }
    } else {
        let shuf128 = _mm256_castsi256_si128(shuf);
        let alpha128 = _mm256_castsi256_si128(alpha);
        let s_px = src.as_chunks::<3>().0;
        let d_px = dst.as_chunks_mut::<4>().0;
        for (s, d) in s_px.iter().zip(d_px.iter_mut()).take(7) {
            let px3 = s[0] as u32 | ((s[1] as u32) << 8) | ((s[2] as u32) << 16);
            let v = _mm_cvtsi32_si128(px3 as i32);
            let out = _mm_or_si128(_mm_shuffle_epi8(v, shuf128), alpha128);
            *d = _mm_cvtsi128_si32(out).to_ne_bytes();
        }
    }
}

#[arcane]
fn expand_rgb_3to4_v3(
    token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    shuf_tbl: &[i8; 32],
    alpha_tbl: &[i8; 32],
) {
    expand_rgb_3to4_row_v3(token, src, dst, shuf_tbl, alpha_tbl);
}

#[arcane]
#[allow(clippy::too_many_arguments)]
fn expand_rgb_3to4_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    shuf_tbl: &[i8; 32],
    alpha_tbl: &[i8; 32],
) {
    strided_copy!(
        |tok, sr, dr| expand_rgb_3to4_row_v3(tok, sr, dr, shuf_tbl, alpha_tbl),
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
fn strip_4to3_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8], shuf_tbl: &[i8; 32]) {
    let shuf = _mm256_loadu_si256(shuf_tbl);
    let npx = (src.len() / 4).min(dst.len() / 3);

    if let Some(tail_px) = npx.checked_sub(8) {
        let pack = _mm256_loadu_si256(&PACK_3X4_PERM_AVX);
        let mut done8 = 0usize;
        if npx >= 32 {
            let (s128, _) = src.as_chunks::<128>();
            let (d96, _) = dst.as_chunks_mut::<96>();
            let quad_blocks = s128.len().min(d96.len());
            for (s, d) in s128.iter().zip(d96.iter_mut()) {
                let [s0, s1, s2, s3] = s.as_chunks::<32>().0 else {
                    unreachable!()
                };
                let p0 = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(_mm256_loadu_si256(s0), shuf),
                    pack,
                );
                let p1 = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(_mm256_loadu_si256(s1), shuf),
                    pack,
                );
                let p2 = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(_mm256_loadu_si256(s2), shuf),
                    pack,
                );
                let p3 = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(_mm256_loadu_si256(s3), shuf),
                    pack,
                );
                _mm256_storeu_si256::<[u8; 32]>((&mut d[0..32]).try_into().unwrap(), p0);
                _mm256_storeu_si256::<[u8; 32]>((&mut d[24..56]).try_into().unwrap(), p1);
                _mm256_storeu_si256::<[u8; 32]>((&mut d[48..80]).try_into().unwrap(), p2);
                let lo3 = _mm256_castsi256_si128(p3);
                let hi3 = _mm256_extracti128_si256::<1>(p3);
                _mm_storeu_si128::<[u8; 16]>((&mut d[72..88]).try_into().unwrap(), lo3);
                d[88..96].copy_from_slice(&(_mm_cvtsi128_si64(hi3) as u64).to_ne_bytes());
            }
            done8 = quad_blocks * 4;
        }

        if let (Some(sr), Some(dr)) = (src.get(done8 * 32..), dst.get_mut(done8 * 24..)) {
            let (s32, _) = sr.as_chunks::<32>();
            let (d24, _) = dr.as_chunks_mut::<24>();
            for (s, d) in s32.iter().zip(d24.iter_mut()).take(3) {
                let packed = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(_mm256_loadu_si256(s), shuf),
                    pack,
                );
                let lo = _mm256_castsi256_si128(packed);
                let hi = _mm256_extracti128_si256::<1>(packed);
                _mm_storeu_si128::<[u8; 16]>((&mut d[0..16]).try_into().unwrap(), lo);
                d[16..24].copy_from_slice(&(_mm_cvtsi128_si64(hi) as u64).to_ne_bytes());
                done8 += 1;
            }
        }

        if done8 * 8 < npx {
            if let (Some(sl), Some(dl)) = (
                src.get(tail_px * 4..).and_then(|r| r.first_chunk::<32>()),
                dst.get_mut(tail_px * 3..)
                    .and_then(|r| r.first_chunk_mut::<24>()),
            ) {
                let packed = _mm256_permutevar8x32_epi32(
                    _mm256_shuffle_epi8(_mm256_loadu_si256(sl), shuf),
                    pack,
                );
                let lo = _mm256_castsi256_si128(packed);
                let hi = _mm256_extracti128_si256::<1>(packed);
                _mm_storeu_si128::<[u8; 16]>((&mut dl[0..16]).try_into().unwrap(), lo);
                dl[16..24].copy_from_slice(&(_mm_cvtsi128_si64(hi) as u64).to_ne_bytes());
            }
        }
    } else {
        let shuf128 = _mm256_castsi256_si128(shuf);
        let s_px = src.as_chunks::<4>().0;
        let d_px = dst.as_chunks_mut::<3>().0;
        for (s, d) in s_px.iter().zip(d_px.iter_mut()).take(7) {
            let v = _mm_cvtsi32_si128(i32::from_ne_bytes(*s));
            let out = _mm_cvtsi128_si32(_mm_shuffle_epi8(v, shuf128)).to_ne_bytes();
            *d = [out[0], out[1], out[2]];
        }
    }
}

#[arcane]
fn strip_4to3_v3(token: X64V3Token, src: &[u8], dst: &mut [u8], shuf_tbl: &[i8; 32]) {
    strip_4to3_row_v3(token, src, dst, shuf_tbl);
}

#[arcane]
#[allow(clippy::too_many_arguments)]
fn strip_4to3_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    shuf_tbl: &[i8; 32],
) {
    strided_copy!(
        |tok, sr, dr| strip_4to3_row_v3(tok, sr, dr, shuf_tbl),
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
pub(super) fn gray_to_4bpp_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let expand = _mm256_loadu_si256(&GRAY_EXPAND_MASK_AVX);
    let alpha = _mm256_loadu_si256(&ALPHA_FF_MASK_AVX);
    let (s_chunks, _) = src.as_chunks::<8>();
    let (d_chunks, _) = dst.as_chunks_mut::<32>();
    let blocks = s_chunks.len().min(d_chunks.len());
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let gray8 = u64::from_ne_bytes(*s);
        let grays = _mm256_set1_epi64x(gray8 as i64);
        let expanded = _mm256_shuffle_epi8(grays, expand);
        let bgra = _mm256_or_si256(expanded, alpha);
        _mm256_storeu_si256(d, bgra);
    }
    if let (Some(s_rem), Some(d_rem)) = (src.get(blocks * 8..), dst.get_mut(blocks * 32..)) {
        for (&v, d) in s_rem
            .iter()
            .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
            .take(7)
        {
            let g = v as u32;
            *d = (g | (g << 8) | (g << 16) | 0xFF00_0000).to_ne_bytes();
        }
    }
}

#[rite]
pub(super) fn gray_alpha_to_4bpp_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let expand = _mm256_loadu_si256(&GA_EXPAND_MASK_AVX);
    let (s_chunks, _) = src.as_chunks::<16>();
    let (d_chunks, _) = dst.as_chunks_mut::<32>();
    let blocks = s_chunks.len().min(d_chunks.len());
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let lo = u64::from_ne_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        let hi = u64::from_ne_bytes([s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]]);
        let gas = _mm256_set_epi64x(hi as i64, lo as i64, hi as i64, lo as i64);
        let bgra = _mm256_shuffle_epi8(gas, expand);
        _mm256_storeu_si256(d, bgra);
    }
    if let (Some(s_rem), Some(d_rem)) = (src.get(blocks * 16..), dst.get_mut(blocks * 32..)) {
        for (ga, d) in s_rem
            .as_chunks::<2>()
            .0
            .iter()
            .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
            .take(7)
        {
            let g = ga[0] as u32;
            *d = (g | (g << 8) | (g << 16) | ((ga[1] as u32) << 24)).to_ne_bytes();
        }
    }
}

// 3bpp swap in-place: use 128-bit SSE pshufb with passthrough for safe 16-byte stores
#[rite]
pub(super) fn swap_bgr_row_v3(_token: X64V3Token, row: &mut [u8]) {
    let mask = _mm_loadu_si128(&BGR_SWAP_SHUF_SSE);
    let mut i = 0;
    while let Some(win) = row.get_mut(i..).and_then(|r| r.first_chunk_mut::<16>()) {
        let v = _mm_loadu_si128(win);
        let shuffled = _mm_shuffle_epi8(v, mask);
        // Store to temp and copy 12 bytes to avoid overlapping 16-byte store-forwarding stalls
        let mut tmp = [0u8; 16];
        _mm_storeu_si128(&mut tmp, shuffled);
        win[..12].copy_from_slice(&tmp[..12]);
        i += 12;
    }
    let rem_len = (row.len() - i) & 15;
    if let Some(rem) = row.get_mut(i..i + rem_len) {
        let rem_px = rem.as_chunks_mut::<3>().0;
        #[expect(
            clippy::needless_range_loop,
            reason = "index counter exposes <=5 bound to ScalarEvolution"
        )]
        for j in 0..rem_px.len() {
            rem_px[j].swap(0, 2);
        }
    }
}

// 3bpp swap copy: same 128-bit approach, write to separate dst
#[rite]
pub(super) fn copy_swap_bgr_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let mask = _mm_loadu_si128(&BGR_SWAP_SHUF_SSE);
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    let mut i = 0;
    while let (Some(s), Some(d)) = (
        src.get(i..).and_then(|r| r.first_chunk::<16>()),
        dst.get_mut(i..).and_then(|r| r.first_chunk_mut::<16>()),
    ) {
        let v = _mm_loadu_si128(s);
        let shuffled = _mm_shuffle_epi8(v, mask);
        _mm_storeu_si128(d, shuffled);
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
// x86-64 AVX2 — ARGB/XRGB rite row implementations (gray)
// ===========================================================================

#[rite]
pub(super) fn gray_to_4bpp_alpha_first_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let expand = _mm256_loadu_si256(&GRAY_EXPAND_ALPHA_FIRST_MASK_AVX);
    let alpha = _mm256_loadu_si256(&ALPHA_FIRST_MASK_AVX);
    let (s_chunks, _) = src.as_chunks::<8>();
    let (d_chunks, _) = dst.as_chunks_mut::<32>();
    let blocks = s_chunks.len().min(d_chunks.len());
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let gray8 = u64::from_ne_bytes(*s);
        let grays = _mm256_set1_epi64x(gray8 as i64);
        let expanded = _mm256_shuffle_epi8(grays, expand);
        let argb = _mm256_or_si256(expanded, alpha);
        _mm256_storeu_si256(d, argb);
    }
    if let (Some(s_rem), Some(d_rem)) = (src.get(blocks * 8..), dst.get_mut(blocks * 32..)) {
        for (&v, d) in s_rem
            .iter()
            .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
            .take(7)
        {
            let g = v as u32;
            *d = (0xFFu32 | (g << 8) | (g << 16) | (g << 24)).to_le_bytes();
        }
    }
}

#[rite]
pub(super) fn gray_alpha_to_4bpp_alpha_first_row_v3(
    _token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
) {
    let expand = _mm256_loadu_si256(&GA_EXPAND_ALPHA_FIRST_MASK_AVX);
    let (s_chunks, _) = src.as_chunks::<16>();
    let (d_chunks, _) = dst.as_chunks_mut::<32>();
    let blocks = s_chunks.len().min(d_chunks.len());
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let lo = u64::from_ne_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
        let hi = u64::from_ne_bytes([s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]]);
        let gas = _mm256_set_epi64x(hi as i64, lo as i64, hi as i64, lo as i64);
        let argb = _mm256_shuffle_epi8(gas, expand);
        _mm256_storeu_si256(d, argb);
    }
    if let (Some(s_rem), Some(d_rem)) = (src.get(blocks * 16..), dst.get_mut(blocks * 32..)) {
        for (ga, d) in s_rem
            .as_chunks::<2>()
            .0
            .iter()
            .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
            .take(7)
        {
            let g = ga[0] as u32;
            *d = ((ga[1] as u32) | (g << 8) | (g << 16) | (g << 24)).to_le_bytes();
        }
    }
}

// ===========================================================================
// x86-64 arcane contiguous wrappers
// ===========================================================================

#[inline(always)]
pub(super) fn swap_br_impl_v3(t: X64V3Token, b: &mut [u8]) {
    shuffle_4bpp_inplace_v3(t, b, &BR_SHUF_MASK_AVX);
}
#[inline(always)]
pub(super) fn copy_swap_br_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    shuffle_4bpp_copy_v3(t, s, d, &BR_SHUF_MASK_AVX);
}
#[inline(always)]
pub(super) fn fill_alpha_impl_v3(t: X64V3Token, b: &mut [u8]) {
    or_4bpp_inplace_v3(t, b, &ALPHA_FF_MASK_AVX);
}
#[inline(always)]
pub(super) fn rgb_to_bgra_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    expand_rgb_3to4_v3(t, s, d, &RGB_TO_BGRA_SHUF_AVX, &ALPHA_FF_MASK_AVX);
}
#[inline(always)]
pub(super) fn rgb_to_rgba_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    expand_rgb_3to4_v3(t, s, d, &RGB_TO_RGBA_SHUF_AVX, &ALPHA_FF_MASK_AVX);
}
#[arcane]
pub(super) fn gray_to_4bpp_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    gray_to_4bpp_row_v3(t, s, d);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    gray_alpha_to_4bpp_row_v3(t, s, d);
}
#[arcane]
pub(super) fn swap_bgr_impl_v3(t: X64V3Token, b: &mut [u8]) {
    swap_bgr_row_v3(t, b);
}
#[arcane]
pub(super) fn copy_swap_bgr_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    copy_swap_bgr_row_v3(t, s, d);
}
#[inline(always)]
pub(super) fn rgba_to_rgb_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    strip_4to3_v3(t, s, d, &RGBA_TO_RGB_SHUF_AVX);
}
#[inline(always)]
pub(super) fn bgra_to_rgb_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    strip_4to3_v3(t, s, d, &BGRA_TO_RGB_SHUF_AVX);
}
#[inline(always)]
pub(super) fn rotate_left_impl_v3(t: X64V3Token, b: &mut [u8]) {
    shuffle_4bpp_inplace_v3(t, b, &ROTATE_LEFT_SHUF_AVX);
}
#[inline(always)]
pub(super) fn copy_rotate_left_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    shuffle_4bpp_copy_v3(t, s, d, &ROTATE_LEFT_SHUF_AVX);
}
#[inline(always)]
pub(super) fn rotate_right_impl_v3(t: X64V3Token, b: &mut [u8]) {
    shuffle_4bpp_inplace_v3(t, b, &ROTATE_RIGHT_SHUF_AVX);
}
#[inline(always)]
pub(super) fn copy_rotate_right_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    shuffle_4bpp_copy_v3(t, s, d, &ROTATE_RIGHT_SHUF_AVX);
}
#[inline(always)]
pub(super) fn reverse_4bpp_impl_v3(t: X64V3Token, b: &mut [u8]) {
    shuffle_4bpp_inplace_v3(t, b, &REVERSE_4BPP_SHUF_AVX);
}
#[inline(always)]
pub(super) fn copy_reverse_4bpp_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    shuffle_4bpp_copy_v3(t, s, d, &REVERSE_4BPP_SHUF_AVX);
}
#[inline(always)]
pub(super) fn fill_alpha_first_impl_v3(t: X64V3Token, b: &mut [u8]) {
    or_4bpp_inplace_v3(t, b, &ALPHA_FIRST_MASK_AVX);
}
#[inline(always)]
pub(super) fn rgb_to_argb_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    expand_rgb_3to4_v3(t, s, d, &RGB_TO_ARGB_SHUF_AVX, &ALPHA_FIRST_MASK_AVX);
}
#[inline(always)]
pub(super) fn rgb_to_abgr_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    expand_rgb_3to4_v3(t, s, d, &RGB_TO_ABGR_SHUF_AVX, &ALPHA_FIRST_MASK_AVX);
}
#[inline(always)]
pub(super) fn argb_to_rgb_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    strip_4to3_v3(t, s, d, &ARGB_TO_RGB_SHUF_AVX);
}
#[inline(always)]
pub(super) fn argb_to_bgr_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    strip_4to3_v3(t, s, d, &ARGB_TO_BGR_SHUF_AVX);
}
#[arcane]
pub(super) fn gray_to_4bpp_alpha_first_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    gray_to_4bpp_alpha_first_row_v3(t, s, d);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_alpha_first_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    gray_alpha_to_4bpp_alpha_first_row_v3(t, s, d);
}

// ===========================================================================
// x86-64 arcane strided wrappers
// ===========================================================================

#[inline(always)]
pub(super) fn swap_br_strided_v3(t: X64V3Token, buf: &mut [u8], w: usize, h: usize, stride: usize) {
    shuffle_4bpp_inplace_strided_v3(t, buf, w, h, stride, &BR_SHUF_MASK_AVX);
}
#[inline(always)]
pub(super) fn copy_swap_br_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    shuffle_4bpp_copy_strided_v3(t, src, dst, w, h, ss, ds, &BR_SHUF_MASK_AVX);
}
#[inline(always)]
pub(super) fn fill_alpha_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    or_4bpp_inplace_strided_v3(t, buf, w, h, stride, &ALPHA_FF_MASK_AVX);
}
#[inline(always)]
pub(super) fn rgb_to_bgra_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    expand_rgb_3to4_strided_v3(
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        &RGB_TO_BGRA_SHUF_AVX,
        &ALPHA_FF_MASK_AVX,
    );
}
#[inline(always)]
pub(super) fn rgb_to_rgba_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    expand_rgb_3to4_strided_v3(
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        &RGB_TO_RGBA_SHUF_AVX,
        &ALPHA_FF_MASK_AVX,
    );
}
#[arcane]
pub(super) fn gray_to_4bpp_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(gray_to_4bpp_row_v3, t, src, dst, w, h, ss, ds, 1, 4);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(gray_alpha_to_4bpp_row_v3, t, src, dst, w, h, ss, ds, 2, 4);
}
#[arcane]
pub(super) fn swap_bgr_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(swap_bgr_row_v3, t, buf, w, h, stride, 3);
}
#[arcane]
pub(super) fn copy_swap_bgr_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(copy_swap_bgr_row_v3, t, src, dst, w, h, ss, ds, 3, 3);
}
#[inline(always)]
pub(super) fn rgba_to_rgb_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strip_4to3_strided_v3(t, src, dst, w, h, ss, ds, &RGBA_TO_RGB_SHUF_AVX);
}
#[inline(always)]
pub(super) fn bgra_to_rgb_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strip_4to3_strided_v3(t, src, dst, w, h, ss, ds, &BGRA_TO_RGB_SHUF_AVX);
}

// ===========================================================================
// x86-64 ARGB/XRGB arcane strided wrappers
// ===========================================================================

#[inline(always)]
pub(super) fn rotate_left_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    shuffle_4bpp_inplace_strided_v3(t, buf, w, h, stride, &ROTATE_LEFT_SHUF_AVX);
}
#[inline(always)]
pub(super) fn copy_rotate_left_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    shuffle_4bpp_copy_strided_v3(t, src, dst, w, h, ss, ds, &ROTATE_LEFT_SHUF_AVX);
}
#[inline(always)]
pub(super) fn rotate_right_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    shuffle_4bpp_inplace_strided_v3(t, buf, w, h, stride, &ROTATE_RIGHT_SHUF_AVX);
}
#[inline(always)]
pub(super) fn copy_rotate_right_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    shuffle_4bpp_copy_strided_v3(t, src, dst, w, h, ss, ds, &ROTATE_RIGHT_SHUF_AVX);
}
#[inline(always)]
pub(super) fn reverse_4bpp_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    shuffle_4bpp_inplace_strided_v3(t, buf, w, h, stride, &REVERSE_4BPP_SHUF_AVX);
}
#[inline(always)]
pub(super) fn copy_reverse_4bpp_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    shuffle_4bpp_copy_strided_v3(t, src, dst, w, h, ss, ds, &REVERSE_4BPP_SHUF_AVX);
}
#[inline(always)]
pub(super) fn fill_alpha_first_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    or_4bpp_inplace_strided_v3(t, buf, w, h, stride, &ALPHA_FIRST_MASK_AVX);
}
#[inline(always)]
pub(super) fn rgb_to_argb_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    expand_rgb_3to4_strided_v3(
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        &RGB_TO_ARGB_SHUF_AVX,
        &ALPHA_FIRST_MASK_AVX,
    );
}
#[inline(always)]
pub(super) fn rgb_to_abgr_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    expand_rgb_3to4_strided_v3(
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        &RGB_TO_ABGR_SHUF_AVX,
        &ALPHA_FIRST_MASK_AVX,
    );
}
#[inline(always)]
pub(super) fn argb_to_rgb_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strip_4to3_strided_v3(t, src, dst, w, h, ss, ds, &ARGB_TO_RGB_SHUF_AVX);
}
#[inline(always)]
pub(super) fn argb_to_bgr_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strip_4to3_strided_v3(t, src, dst, w, h, ss, ds, &ARGB_TO_BGR_SHUF_AVX);
}
#[arcane]
pub(super) fn gray_to_4bpp_alpha_first_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(
        gray_to_4bpp_alpha_first_row_v3,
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
pub(super) fn gray_alpha_to_4bpp_alpha_first_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(
        gray_alpha_to_4bpp_alpha_first_row_v3,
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

// ===========================================================================
// Integer depth and weighted luma
// ===========================================================================

mod sample_ops {
    use archmage::prelude::*;

    // -----------------------------------------------------------------------
    // Depth conversions — AVX2 rite row implementations
    // -----------------------------------------------------------------------

    #[rite]
    pub(in crate::bytes) fn convert_u8_to_u16_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let mul257 = _mm256_set1_epi16(257);
        let n = src.len().min(dst.len() / 2);
        let (s_chunks, s_rem) = src[..n].as_chunks::<16>();
        let (d_chunks, d_rem) = dst[..n * 2].as_chunks_mut::<32>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let v = _mm_loadu_si128(s);
            let wide = _mm256_cvtepu8_epi16(v);
            let result = _mm256_mullo_epi16(wide, mul257);
            _mm256_storeu_si256(d, result);
        }
        for (&s, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<2>().0.iter_mut()) {
            *d = (s as u16 * 257).to_ne_bytes();
        }
    }

    #[rite]
    pub(in crate::bytes) fn convert_u16_to_u8_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let mul255 = _mm256_set1_epi32(255);
        // floor((v + 128) / 257), exact for every u16.
        let bias = _mm256_set1_epi32(129);
        let n = (src.len() / 2).min(dst.len());
        let (s_chunks, s_rem) = src[..n * 2].as_chunks::<16>();
        let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<8>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let v = _mm_loadu_si128(s);
            let wide = _mm256_cvtepu16_epi32(v);
            let prod = _mm256_mullo_epi32(_mm256_add_epi32(wide, bias), mul255);
            let shifted = _mm256_srli_epi32::<16>(prod);
            let packed16 = _mm256_packus_epi32(shifted, shifted);
            let packed8 = _mm256_packus_epi16(packed16, packed16);
            let lo = _mm256_extracti128_si256::<0>(packed8);
            let hi = _mm256_extracti128_si256::<1>(packed8);
            let combined = _mm_unpacklo_epi32(lo, hi);
            let mut tmp = [0u8; 16];
            _mm_storeu_si128(&mut tmp, combined);
            d.copy_from_slice(&tmp[..8]);
        }
        for (s, d) in s_rem.as_chunks::<2>().0.iter().zip(d_rem.iter_mut()) {
            let v = u16::from_ne_bytes(*s);
            *d = ((v as u32 + 128) / 257) as u8;
        }
    }

    // -----------------------------------------------------------------------
    // Weighted luma — AVX2 rite row implementations
    // -----------------------------------------------------------------------

    /// 4bpp→gray luma via 16-bit multiply. Processes 8 RGBA pixels per iteration.
    ///
    /// Uses channel extraction + u16 multiply instead of `maddubs` because weights
    /// can exceed 127 (e.g. BT.709 green = 183) and `maddubs` treats the second
    /// operand as signed i8.
    #[rite]
    pub(in crate::bytes) fn luma_4bpp_row_v3(
        _t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w0: u8,
        w1: u8,
        w2: u8,
    ) {
        let r_shuf = _mm256_set_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 12, 8, 4, 0, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, 12, 8, 4, 0,
        );
        let g_shuf = _mm256_set_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 13, 9, 5, 1, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, 13, 9, 5, 1,
        );
        let b_shuf = _mm256_set_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 14, 10, 6, 2, -1, -1, -1, -1, -1, -1,
            -1, -1, -1, -1, -1, -1, 14, 10, 6, 2,
        );
        let w_r = _mm256_set1_epi16(w0 as i16);
        let w_g = _mm256_set1_epi16(w1 as i16);
        let w_b = _mm256_set1_epi16(w2 as i16);
        let add128 = _mm256_set1_epi16(128);
        let zero = _mm256_setzero_si256();

        let n = (src.len() / 4).min(dst.len());
        let (s_chunks, s_rem) = src[..n * 4].as_chunks::<32>();
        let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<8>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let pixels = _mm256_loadu_si256(s);

            let r8 = _mm256_shuffle_epi8(pixels, r_shuf);
            let g8 = _mm256_shuffle_epi8(pixels, g_shuf);
            let b8 = _mm256_shuffle_epi8(pixels, b_shuf);

            let r16 = _mm256_unpacklo_epi8(r8, zero);
            let g16 = _mm256_unpacklo_epi8(g8, zero);
            let b16 = _mm256_unpacklo_epi8(b8, zero);

            let sum = _mm256_add_epi16(
                _mm256_add_epi16(_mm256_mullo_epi16(r16, w_r), _mm256_mullo_epi16(g16, w_g)),
                _mm256_add_epi16(_mm256_mullo_epi16(b16, w_b), add128),
            );

            let shifted = _mm256_srli_epi16::<8>(sum);
            let packed = _mm256_packus_epi16(shifted, zero);

            let lo = _mm256_extracti128_si256::<0>(packed);
            let hi = _mm256_extracti128_si256::<1>(packed);
            let combined = _mm_unpacklo_epi32(lo, hi);
            let mut tmp = [0u8; 16];
            _mm_storeu_si128(&mut tmp, combined);
            d.copy_from_slice(&tmp[..8]);
        }
        for (px, d) in s_rem.as_chunks::<4>().0.iter().zip(d_rem.iter_mut()) {
            *d = ((px[0] as u16 * w0 as u16
                + px[1] as u16 * w1 as u16
                + px[2] as u16 * w2 as u16
                + 128)
                >> 8) as u8;
        }
    }

    /// 3bpp→gray luma. Scalar fallback (3-byte stride is awkward for AVX2).
    #[rite]
    pub(in crate::bytes) fn luma_3bpp_row_v3(
        _t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w0: u8,
        w1: u8,
        w2: u8,
    ) {
        for (px, d) in src.as_chunks::<3>().0.iter().zip(dst.iter_mut()) {
            *d = ((px[0] as u16 * w0 as u16
                + px[1] as u16 * w1 as u16
                + px[2] as u16 * w2 as u16
                + 128)
                >> 8) as u8;
        }
    }

    macro_rules! luma_v3_wrappers {
        (
            $r:expr, $g:expr, $b:expr;
            $rgb_impl:ident, $rgb_strided:ident;
            $bgr_impl:ident, $bgr_strided:ident;
            $rgba_impl:ident, $rgba_strided:ident;
            $bgra_impl:ident, $bgra_strided:ident;
        ) => {
            #[arcane]
            pub(in crate::bytes) fn $rgb_impl(t: X64V3Token, s: &[u8], d: &mut [u8]) {
                luma_3bpp_row_v3(t, s, d, $r, $g, $b);
            }
            #[arcane]
            pub(in crate::bytes) fn $bgr_impl(t: X64V3Token, s: &[u8], d: &mut [u8]) {
                luma_3bpp_row_v3(t, s, d, $b, $g, $r);
            }
            #[arcane]
            pub(in crate::bytes) fn $rgba_impl(t: X64V3Token, s: &[u8], d: &mut [u8]) {
                luma_4bpp_row_v3(t, s, d, $r, $g, $b);
            }
            #[arcane]
            pub(in crate::bytes) fn $bgra_impl(t: X64V3Token, s: &[u8], d: &mut [u8]) {
                luma_4bpp_row_v3(t, s, d, $b, $g, $r);
            }
            #[arcane]
            pub(in crate::bytes) fn $rgb_strided(
                t: X64V3Token,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                strided_copy!(
                    |tok, sr, dr| luma_3bpp_row_v3(tok, sr, dr, $r, $g, $b),
                    t,
                    src,
                    dst,
                    w,
                    h,
                    ss,
                    ds,
                    3,
                    1
                );
            }
            #[arcane]
            pub(in crate::bytes) fn $bgr_strided(
                t: X64V3Token,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                strided_copy!(
                    |tok, sr, dr| luma_3bpp_row_v3(tok, sr, dr, $b, $g, $r),
                    t,
                    src,
                    dst,
                    w,
                    h,
                    ss,
                    ds,
                    3,
                    1
                );
            }
            #[arcane]
            pub(in crate::bytes) fn $rgba_strided(
                t: X64V3Token,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                strided_copy!(
                    |tok, sr, dr| luma_4bpp_row_v3(tok, sr, dr, $r, $g, $b),
                    t,
                    src,
                    dst,
                    w,
                    h,
                    ss,
                    ds,
                    4,
                    1
                );
            }
            #[arcane]
            pub(in crate::bytes) fn $bgra_strided(
                t: X64V3Token,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                strided_copy!(
                    |tok, sr, dr| luma_4bpp_row_v3(tok, sr, dr, $b, $g, $r),
                    t,
                    src,
                    dst,
                    w,
                    h,
                    ss,
                    ds,
                    4,
                    1
                );
            }
        };
    }

    luma_v3_wrappers!(
        54, 183, 19;
        rgb_to_gray_bt709_impl_v3, rgb_to_gray_bt709_strided_v3;
        bgr_to_gray_bt709_impl_v3, bgr_to_gray_bt709_strided_v3;
        rgba_to_gray_bt709_impl_v3, rgba_to_gray_bt709_strided_v3;
        bgra_to_gray_bt709_impl_v3, bgra_to_gray_bt709_strided_v3;
    );
    luma_v3_wrappers!(
        77, 150, 29;
        rgb_to_gray_bt601_impl_v3, rgb_to_gray_bt601_strided_v3;
        bgr_to_gray_bt601_impl_v3, bgr_to_gray_bt601_strided_v3;
        rgba_to_gray_bt601_impl_v3, rgba_to_gray_bt601_strided_v3;
        bgra_to_gray_bt601_impl_v3, bgra_to_gray_bt601_strided_v3;
    );
    luma_v3_wrappers!(
        67, 174, 15;
        rgb_to_gray_bt2020_impl_v3, rgb_to_gray_bt2020_strided_v3;
        bgr_to_gray_bt2020_impl_v3, bgr_to_gray_bt2020_strided_v3;
        rgba_to_gray_bt2020_impl_v3, rgba_to_gray_bt2020_strided_v3;
        bgra_to_gray_bt2020_impl_v3, bgra_to_gray_bt2020_strided_v3;
    );

    // Depth conversion arcane contiguous wrappers
    #[arcane]
    pub(in crate::bytes) fn convert_u8_to_u16_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        convert_u8_to_u16_row_v3(t, s, d);
    }
    #[arcane]
    pub(in crate::bytes) fn convert_u16_to_u8_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        convert_u16_to_u8_row_v3(t, s, d);
    }

    // Depth conversion strided wrappers
    #[arcane]
    pub(in crate::bytes) fn convert_u8_to_u16_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(convert_u8_to_u16_row_v3, t, src, dst, w, h, ss, ds, 1, 2);
    }
    #[arcane]
    pub(in crate::bytes) fn convert_u16_to_u8_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(convert_u16_to_u8_row_v3, t, src, dst, w, h, ss, ds, 2, 1);
    }
}

pub(super) use sample_ops::*;
