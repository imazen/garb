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
fn gray_to_4bpp_shared_row_v3(
    _token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    expand_tbl: &[i8; 32],
    alpha_tbl: &[i8; 32],
) {
    let expand = _mm256_loadu_si256(expand_tbl);
    let alpha = _mm256_loadu_si256(alpha_tbl);
    let (s_chunks, _) = src.as_chunks::<8>();
    let (d_chunks, _) = dst.as_chunks_mut::<32>();
    let blocks = s_chunks.len().min(d_chunks.len());
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let gray8 = u64::from_ne_bytes(*s);
        let grays = _mm256_set1_epi64x(gray8 as i64);
        let out = _mm256_or_si256(_mm256_shuffle_epi8(grays, expand), alpha);
        _mm256_storeu_si256(d, out);
    }
    if let (Some(s_rem), Some(d_rem)) = (src.get(blocks * 8..), dst.get_mut(blocks * 32..)) {
        let alpha32 = _mm_cvtsi128_si32(_mm256_castsi256_si128(alpha)) as u32;
        for (&v, d) in s_rem
            .iter()
            .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
            .take(7)
        {
            *d = ((v as u32).wrapping_mul(0x0101_0101) | alpha32).to_ne_bytes();
        }
    }
}

#[arcane]
fn gray_to_4bpp_shared_v3(
    token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    expand_tbl: &[i8; 32],
    alpha_tbl: &[i8; 32],
) {
    gray_to_4bpp_shared_row_v3(token, src, dst, expand_tbl, alpha_tbl);
}

#[arcane]
#[allow(clippy::too_many_arguments)]
fn gray_to_4bpp_shared_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    expand_tbl: &[i8; 32],
    alpha_tbl: &[i8; 32],
) {
    strided_copy!(
        |tok, sr, dr| gray_to_4bpp_shared_row_v3(tok, sr, dr, expand_tbl, alpha_tbl),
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
fn gray_alpha_to_4bpp_shared_row_v3(
    _token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    expand_tbl: &[i8; 32],
) {
    let expand = _mm256_loadu_si256(expand_tbl);
    let (s_chunks, _) = src.as_chunks::<16>();
    let (d_chunks, _) = dst.as_chunks_mut::<32>();
    let blocks = s_chunks.len().min(d_chunks.len());
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let gas = _mm256_broadcastsi128_si256(_mm_loadu_si128(s));
        _mm256_storeu_si256(d, _mm256_shuffle_epi8(gas, expand));
    }
    if let (Some(s_rem), Some(d_rem)) = (src.get(blocks * 16..), dst.get_mut(blocks * 32..)) {
        let exp128 = _mm256_castsi256_si128(expand);
        for (ga, d) in s_rem
            .as_chunks::<2>()
            .0
            .iter()
            .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
            .take(7)
        {
            let ga16 = ga[0] as u32 | ((ga[1] as u32) << 8);
            let out = _mm_shuffle_epi8(_mm_cvtsi32_si128(ga16 as i32), exp128);
            *d = _mm_cvtsi128_si32(out).to_ne_bytes();
        }
    }
}

#[arcane]
fn gray_alpha_to_4bpp_shared_v3(
    token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    expand_tbl: &[i8; 32],
) {
    gray_alpha_to_4bpp_shared_row_v3(token, src, dst, expand_tbl);
}

#[arcane]
#[allow(clippy::too_many_arguments)]
fn gray_alpha_to_4bpp_shared_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    expand_tbl: &[i8; 32],
) {
    strided_copy!(
        |tok, sr, dr| gray_alpha_to_4bpp_shared_row_v3(tok, sr, dr, expand_tbl),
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
#[inline(always)]
pub(super) fn gray_to_4bpp_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    gray_to_4bpp_shared_v3(t, s, d, &GRAY_EXPAND_MASK_AVX, &ALPHA_FF_MASK_AVX);
}
#[inline(always)]
pub(super) fn gray_alpha_to_4bpp_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    gray_alpha_to_4bpp_shared_v3(t, s, d, &GA_EXPAND_MASK_AVX);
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
#[inline(always)]
pub(super) fn gray_to_4bpp_alpha_first_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    gray_to_4bpp_shared_v3(
        t,
        s,
        d,
        &GRAY_EXPAND_ALPHA_FIRST_MASK_AVX,
        &ALPHA_FIRST_MASK_AVX,
    );
}
#[inline(always)]
pub(super) fn gray_alpha_to_4bpp_alpha_first_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    gray_alpha_to_4bpp_shared_v3(t, s, d, &GA_EXPAND_ALPHA_FIRST_MASK_AVX);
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
#[inline(always)]
pub(super) fn gray_to_4bpp_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    gray_to_4bpp_shared_strided_v3(
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        &GRAY_EXPAND_MASK_AVX,
        &ALPHA_FF_MASK_AVX,
    );
}
#[inline(always)]
pub(super) fn gray_alpha_to_4bpp_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    gray_alpha_to_4bpp_shared_strided_v3(t, src, dst, w, h, ss, ds, &GA_EXPAND_MASK_AVX);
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
#[inline(always)]
pub(super) fn gray_to_4bpp_alpha_first_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    gray_to_4bpp_shared_strided_v3(
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        &GRAY_EXPAND_ALPHA_FIRST_MASK_AVX,
        &ALPHA_FIRST_MASK_AVX,
    );
}
#[inline(always)]
pub(super) fn gray_alpha_to_4bpp_alpha_first_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    gray_alpha_to_4bpp_shared_strided_v3(
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        &GA_EXPAND_ALPHA_FIRST_MASK_AVX,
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

    /// u8 → u16 via byte duplication (`v * 257 == (v << 8) | v`). 32 elements/iter.
    #[rite]
    pub(in crate::bytes) fn convert_u8_to_u16_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 2);
        if let Some(tail) = n.checked_sub(16) {
            let (s32, _) = src[..n].as_chunks::<32>();
            let (d64, _) = dst[..n * 2].as_chunks_mut::<64>();
            let blocks = s32.len().min(d64.len());
            for (s, d) in s32.iter().zip(d64.iter_mut()) {
                let v = _mm256_loadu_si256(s);
                let lo = _mm256_unpacklo_epi8(v, v);
                let hi = _mm256_unpackhi_epi8(v, v);
                let out0 = _mm256_permute2x128_si256::<0x20>(lo, hi);
                let out1 = _mm256_permute2x128_si256::<0x31>(lo, hi);
                let [d0, d1] = d.as_chunks_mut::<32>().0 else {
                    unreachable!()
                };
                _mm256_storeu_si256(d0, out0);
                _mm256_storeu_si256(d1, out1);
            }
            let mut done = blocks * 32;
            if done + 16 <= n {
                if let (Some(s16), Some(d32)) = (
                    src.get(done..).and_then(|r| r.first_chunk::<16>()),
                    dst.get_mut(done * 2..)
                        .and_then(|r| r.first_chunk_mut::<32>()),
                ) {
                    let v = _mm_loadu_si128(s16);
                    let [d0, d1] = d32.as_chunks_mut::<16>().0 else {
                        unreachable!()
                    };
                    _mm_storeu_si128(d0, _mm_unpacklo_epi8(v, v));
                    _mm_storeu_si128(d1, _mm_unpackhi_epi8(v, v));
                    done += 16;
                }
            }
            if done < n {
                if let (Some(s16), Some(d32)) = (
                    src.get(tail..).and_then(|r| r.first_chunk::<16>()),
                    dst.get_mut(tail * 2..)
                        .and_then(|r| r.first_chunk_mut::<32>()),
                ) {
                    let v = _mm_loadu_si128(s16);
                    let [d0, d1] = d32.as_chunks_mut::<16>().0 else {
                        unreachable!()
                    };
                    _mm_storeu_si128(d0, _mm_unpacklo_epi8(v, v));
                    _mm_storeu_si128(d1, _mm_unpackhi_epi8(v, v));
                }
            }
        } else {
            for (&s, d) in src[..n]
                .iter()
                .zip(dst[..n * 2].as_chunks_mut::<2>().0.iter_mut())
                .take(15)
            {
                *d = [s, s];
            }
        }
    }

    /// u16 → u8 rounded to nearest: `((mulhi_u16(v, 0xFF01) + 128) >> 8) == (v + 128) / 257`
    /// (exact for all 65,536 u16 values). 32 elements/iter + overlapping 16-element tail.
    #[rite]
    pub(in crate::bytes) fn convert_u16_to_u8_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let mul_ff01 = _mm256_set1_epi16(0xFF01u16 as i16);
        let add128 = _mm256_set1_epi16(128);
        let n = (src.len() / 2).min(dst.len());
        if let Some(tail) = n.checked_sub(16) {
            let (s64, _) = src[..n * 2].as_chunks::<64>();
            let (d32, _) = dst[..n].as_chunks_mut::<32>();
            let blocks = s64.len().min(d32.len());
            for (s, d) in s64.iter().zip(d32.iter_mut()) {
                let [s0, s1] = s.as_chunks::<32>().0 else {
                    unreachable!()
                };
                let v0 = _mm256_loadu_si256(s0);
                let v1 = _mm256_loadu_si256(s1);
                let r0 = _mm256_srli_epi16::<8>(_mm256_add_epi16(
                    _mm256_mulhi_epu16(v0, mul_ff01),
                    add128,
                ));
                let r1 = _mm256_srli_epi16::<8>(_mm256_add_epi16(
                    _mm256_mulhi_epu16(v1, mul_ff01),
                    add128,
                ));
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r0, r1));
                _mm256_storeu_si256(d, packed);
            }
            let mut done = blocks * 32;
            if done + 16 <= n {
                if let (Some(s32), Some(d16)) = (
                    src.get(done * 2..).and_then(|r| r.first_chunk::<32>()),
                    dst.get_mut(done..).and_then(|r| r.first_chunk_mut::<16>()),
                ) {
                    let v = _mm256_loadu_si256(s32);
                    let r = _mm256_srli_epi16::<8>(_mm256_add_epi16(
                        _mm256_mulhi_epu16(v, mul_ff01),
                        add128,
                    ));
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r, r));
                    _mm_storeu_si128(d16, _mm256_castsi256_si128(packed));
                    done += 16;
                }
            }
            if done < n {
                if let (Some(s32), Some(d16)) = (
                    src.get(tail * 2..).and_then(|r| r.first_chunk::<32>()),
                    dst.get_mut(tail..).and_then(|r| r.first_chunk_mut::<16>()),
                ) {
                    let v = _mm256_loadu_si256(s32);
                    let r = _mm256_srli_epi16::<8>(_mm256_add_epi16(
                        _mm256_mulhi_epu16(v, mul_ff01),
                        add128,
                    ));
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(r, r));
                    _mm_storeu_si128(d16, _mm256_castsi256_si128(packed));
                }
            }
        } else {
            for (s, d) in src[..n * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(dst[..n].iter_mut())
                .take(15)
            {
                let v = u16::from_ne_bytes(*s);
                *d = ((v as u32 + 128) / 257) as u8;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Gray layout conversions — AVX2/SSSE3 rite row implementations
    // -----------------------------------------------------------------------

    const GRAY_TO_RGB_M0: [i8; 16] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5];
    const GRAY_TO_RGB_M1: [i8; 16] = [5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10];
    const GRAY_TO_RGB_M2: [i8; 16] = [
        10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15,
    ];
    const GA_EVEN_SHUF: [i8; 16] = [0, 2, 4, 6, 8, 10, 12, 14, -1, -1, -1, -1, -1, -1, -1, -1];

    #[rite]
    pub(in crate::bytes) fn gray_to_rgb_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 3);
        if let Some(tail) = n.checked_sub(16) {
            let m0 = _mm_loadu_si128(&GRAY_TO_RGB_M0);
            let m1 = _mm_loadu_si128(&GRAY_TO_RGB_M1);
            let m2 = _mm_loadu_si128(&GRAY_TO_RGB_M2);
            let (s16, _) = src[..n].as_chunks::<16>();
            let (d48, _) = dst[..n * 3].as_chunks_mut::<48>();
            let blocks = s16.len().min(d48.len());
            for (s, d) in s16.iter().zip(d48.iter_mut()) {
                let g = _mm_loadu_si128(s);
                let [d0, d1, d2] = d.as_chunks_mut::<16>().0 else {
                    unreachable!()
                };
                _mm_storeu_si128(d0, _mm_shuffle_epi8(g, m0));
                _mm_storeu_si128(d1, _mm_shuffle_epi8(g, m1));
                _mm_storeu_si128(d2, _mm_shuffle_epi8(g, m2));
            }
            if blocks * 16 < n {
                if let (Some(sl), Some(dl)) = (
                    src.get(tail..).and_then(|r| r.first_chunk::<16>()),
                    dst.get_mut(tail * 3..)
                        .and_then(|r| r.first_chunk_mut::<48>()),
                ) {
                    let g = _mm_loadu_si128(sl);
                    let [d0, d1, d2] = dl.as_chunks_mut::<16>().0 else {
                        unreachable!()
                    };
                    _mm_storeu_si128(d0, _mm_shuffle_epi8(g, m0));
                    _mm_storeu_si128(d1, _mm_shuffle_epi8(g, m1));
                    _mm_storeu_si128(d2, _mm_shuffle_epi8(g, m2));
                }
            }
        } else {
            for (&g, d) in src[..n]
                .iter()
                .zip(dst[..n * 3].as_chunks_mut::<3>().0.iter_mut())
                .take(15)
            {
                *d = [g, g, g];
            }
        }
    }

    #[rite]
    pub(in crate::bytes) fn gray_alpha_to_rgb_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let n = (src.len() / 2).min(dst.len() / 3);
        if let Some(tail) = n.checked_sub(16) {
            let even = _mm_loadu_si128(&GA_EVEN_SHUF);
            let m0 = _mm_loadu_si128(&GRAY_TO_RGB_M0);
            let m1 = _mm_loadu_si128(&GRAY_TO_RGB_M1);
            let m2 = _mm_loadu_si128(&GRAY_TO_RGB_M2);
            let (s32, _) = src[..n * 2].as_chunks::<32>();
            let (d48, _) = dst[..n * 3].as_chunks_mut::<48>();
            let blocks = s32.len().min(d48.len());
            for (s, d) in s32.iter().zip(d48.iter_mut()) {
                let [s0, s1] = s.as_chunks::<16>().0 else {
                    unreachable!()
                };
                let lo = _mm_shuffle_epi8(_mm_loadu_si128(s0), even);
                let hi = _mm_shuffle_epi8(_mm_loadu_si128(s1), even);
                let g = _mm_unpacklo_epi64(lo, hi);
                let [d0, d1, d2] = d.as_chunks_mut::<16>().0 else {
                    unreachable!()
                };
                _mm_storeu_si128(d0, _mm_shuffle_epi8(g, m0));
                _mm_storeu_si128(d1, _mm_shuffle_epi8(g, m1));
                _mm_storeu_si128(d2, _mm_shuffle_epi8(g, m2));
            }
            if blocks * 16 < n {
                if let (Some(sl), Some(dl)) = (
                    src.get(tail * 2..).and_then(|r| r.first_chunk::<32>()),
                    dst.get_mut(tail * 3..)
                        .and_then(|r| r.first_chunk_mut::<48>()),
                ) {
                    let [s0, s1] = sl.as_chunks::<16>().0 else {
                        unreachable!()
                    };
                    let lo = _mm_shuffle_epi8(_mm_loadu_si128(s0), even);
                    let hi = _mm_shuffle_epi8(_mm_loadu_si128(s1), even);
                    let g = _mm_unpacklo_epi64(lo, hi);
                    let [d0, d1, d2] = dl.as_chunks_mut::<16>().0 else {
                        unreachable!()
                    };
                    _mm_storeu_si128(d0, _mm_shuffle_epi8(g, m0));
                    _mm_storeu_si128(d1, _mm_shuffle_epi8(g, m1));
                    _mm_storeu_si128(d2, _mm_shuffle_epi8(g, m2));
                }
            }
        } else {
            for (ga, d) in src[..n * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(dst[..n * 3].as_chunks_mut::<3>().0.iter_mut())
                .take(15)
            {
                let g = ga[0];
                *d = [g, g, g];
            }
        }
    }

    #[rite]
    pub(in crate::bytes) fn gray_to_gray_alpha_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 2);
        if let Some(tail) = n.checked_sub(16) {
            let ff = _mm256_set1_epi8(-1);
            let ff128 = _mm256_castsi256_si128(ff);
            let (s32, _) = src[..n].as_chunks::<32>();
            let (d64, _) = dst[..n * 2].as_chunks_mut::<64>();
            let blocks = s32.len().min(d64.len());
            for (s, d) in s32.iter().zip(d64.iter_mut()) {
                let v = _mm256_loadu_si256(s);
                let lo = _mm256_unpacklo_epi8(v, ff);
                let hi = _mm256_unpackhi_epi8(v, ff);
                let out0 = _mm256_permute2x128_si256::<0x20>(lo, hi);
                let out1 = _mm256_permute2x128_si256::<0x31>(lo, hi);
                let [d0, d1] = d.as_chunks_mut::<32>().0 else {
                    unreachable!()
                };
                _mm256_storeu_si256(d0, out0);
                _mm256_storeu_si256(d1, out1);
            }
            let mut done = blocks * 32;
            if done + 16 <= n {
                if let (Some(s16), Some(d32)) = (
                    src.get(done..).and_then(|r| r.first_chunk::<16>()),
                    dst.get_mut(done * 2..)
                        .and_then(|r| r.first_chunk_mut::<32>()),
                ) {
                    let v = _mm_loadu_si128(s16);
                    let [d0, d1] = d32.as_chunks_mut::<16>().0 else {
                        unreachable!()
                    };
                    _mm_storeu_si128(d0, _mm_unpacklo_epi8(v, ff128));
                    _mm_storeu_si128(d1, _mm_unpackhi_epi8(v, ff128));
                    done += 16;
                }
            }
            if done < n {
                if let (Some(s16), Some(d32)) = (
                    src.get(tail..).and_then(|r| r.first_chunk::<16>()),
                    dst.get_mut(tail * 2..)
                        .and_then(|r| r.first_chunk_mut::<32>()),
                ) {
                    let v = _mm_loadu_si128(s16);
                    let [d0, d1] = d32.as_chunks_mut::<16>().0 else {
                        unreachable!()
                    };
                    _mm_storeu_si128(d0, _mm_unpacklo_epi8(v, ff128));
                    _mm_storeu_si128(d1, _mm_unpackhi_epi8(v, ff128));
                }
            }
        } else {
            for (&g, d) in src[..n]
                .iter()
                .zip(dst[..n * 2].as_chunks_mut::<2>().0.iter_mut())
                .take(15)
            {
                *d = [g, 255];
            }
        }
    }

    #[rite]
    pub(in crate::bytes) fn gray_alpha_to_gray_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let n = (src.len() / 2).min(dst.len());
        if let Some(tail) = n.checked_sub(16) {
            let mask_even = _mm256_set1_epi16(0x00FF);
            let mask_even128 = _mm256_castsi256_si128(mask_even);
            let (s64, _) = src[..n * 2].as_chunks::<64>();
            let (d32, _) = dst[..n].as_chunks_mut::<32>();
            let blocks = s64.len().min(d32.len());
            for (s, d) in s64.iter().zip(d32.iter_mut()) {
                let [s0, s1] = s.as_chunks::<32>().0 else {
                    unreachable!()
                };
                let e0 = _mm256_and_si256(_mm256_loadu_si256(s0), mask_even);
                let e1 = _mm256_and_si256(_mm256_loadu_si256(s1), mask_even);
                let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(e0, e1));
                _mm256_storeu_si256(d, packed);
            }
            let mut done = blocks * 32;
            if done + 16 <= n {
                if let (Some(s32), Some(d16)) = (
                    src.get(done * 2..).and_then(|r| r.first_chunk::<32>()),
                    dst.get_mut(done..).and_then(|r| r.first_chunk_mut::<16>()),
                ) {
                    let [s0, s1] = s32.as_chunks::<16>().0 else {
                        unreachable!()
                    };
                    let e0 = _mm_and_si128(_mm_loadu_si128(s0), mask_even128);
                    let e1 = _mm_and_si128(_mm_loadu_si128(s1), mask_even128);
                    _mm_storeu_si128(d16, _mm_packus_epi16(e0, e1));
                    done += 16;
                }
            }
            if done < n {
                if let (Some(s32), Some(d16)) = (
                    src.get(tail * 2..).and_then(|r| r.first_chunk::<32>()),
                    dst.get_mut(tail..).and_then(|r| r.first_chunk_mut::<16>()),
                ) {
                    let [s0, s1] = s32.as_chunks::<16>().0 else {
                        unreachable!()
                    };
                    let e0 = _mm_and_si128(_mm_loadu_si128(s0), mask_even128);
                    let e1 = _mm_and_si128(_mm_loadu_si128(s1), mask_even128);
                    _mm_storeu_si128(d16, _mm_packus_epi16(e0, e1));
                }
            }
        } else {
            for (ga, d) in src[..n * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .zip(dst[..n].iter_mut())
                .take(15)
            {
                *d = ga[0];
            }
        }
    }

    // -----------------------------------------------------------------------
    // Weighted luma — shared AVX2 kernels (4bpp vpmaddwd + 3bpp)
    // -----------------------------------------------------------------------

    /// 4bpp→gray luma via 16-bit `vpmaddwd`. Processes 16 RGBA/BGRA pixels per iter.
    ///
    /// `rb_w` packs `w0 | (w2 << 16)`; `ga_w` holds `w1` (high 16 bits = 0 to ignore alpha).
    #[rite]
    fn luma_4bpp_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8], rb_w: i32, ga_w: i32) {
        let n = (src.len() / 4).min(dst.len());
        if let Some(tail) = n.checked_sub(16) {
            let w_rb = _mm256_set1_epi32(rb_w);
            let w_ga = _mm256_set1_epi32(ga_w);
            let mask_ff = _mm256_set1_epi16(0x00FF);
            let add128 = _mm256_set1_epi32(128);

            let (s64, _) = src[..n * 4].as_chunks::<64>();
            let (d16, _) = dst[..n].as_chunks_mut::<16>();
            let blocks = s64.len().min(d16.len());
            for (s, d) in s64.iter().zip(d16.iter_mut()) {
                let [s0, s1] = s.as_chunks::<32>().0 else {
                    unreachable!()
                };
                let p0 = _mm256_loadu_si256(s0);
                let p1 = _mm256_loadu_si256(s1);

                let rb0 = _mm256_and_si256(p0, mask_ff);
                let ga0 = _mm256_srli_epi16::<8>(p0);
                let sum0 = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(rb0, w_rb), _mm256_madd_epi16(ga0, w_ga)),
                    add128,
                );
                let l0 = _mm256_srli_epi32::<8>(sum0);

                let rb1 = _mm256_and_si256(p1, mask_ff);
                let ga1 = _mm256_srli_epi16::<8>(p1);
                let sum1 = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_madd_epi16(rb1, w_rb), _mm256_madd_epi16(ga1, w_ga)),
                    add128,
                );
                let l1 = _mm256_srli_epi32::<8>(sum1);

                let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(l0, l1));
                let out = _mm_packus_epi16(
                    _mm256_castsi256_si128(p16),
                    _mm256_extracti128_si256::<1>(p16),
                );
                _mm_storeu_si128(d, out);
            }
            if blocks * 16 < n {
                if let (Some(sl), Some(dl)) = (
                    src.get(tail * 4..).and_then(|r| r.first_chunk::<64>()),
                    dst.get_mut(tail..).and_then(|r| r.first_chunk_mut::<16>()),
                ) {
                    let [s0, s1] = sl.as_chunks::<32>().0 else {
                        unreachable!()
                    };
                    let p0 = _mm256_loadu_si256(s0);
                    let p1 = _mm256_loadu_si256(s1);

                    let rb0 = _mm256_and_si256(p0, mask_ff);
                    let ga0 = _mm256_srli_epi16::<8>(p0);
                    let sum0 = _mm256_add_epi32(
                        _mm256_add_epi32(
                            _mm256_madd_epi16(rb0, w_rb),
                            _mm256_madd_epi16(ga0, w_ga),
                        ),
                        add128,
                    );
                    let l0 = _mm256_srli_epi32::<8>(sum0);

                    let rb1 = _mm256_and_si256(p1, mask_ff);
                    let ga1 = _mm256_srli_epi16::<8>(p1);
                    let sum1 = _mm256_add_epi32(
                        _mm256_add_epi32(
                            _mm256_madd_epi16(rb1, w_rb),
                            _mm256_madd_epi16(ga1, w_ga),
                        ),
                        add128,
                    );
                    let l1 = _mm256_srli_epi32::<8>(sum1);

                    let p16 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(l0, l1));
                    let out = _mm_packus_epi16(
                        _mm256_castsi256_si128(p16),
                        _mm256_extracti128_si256::<1>(p16),
                    );
                    _mm_storeu_si128(dl, out);
                }
            }
        } else {
            let w0 = (rb_w & 0xFF) as u16;
            let w1 = (ga_w & 0xFF) as u16;
            let w2 = ((rb_w >> 16) & 0xFF) as u16;
            for (px, d) in src[..n * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(dst[..n].iter_mut())
                .take(15)
            {
                *d = ((px[0] as u16 * w0 + px[1] as u16 * w1 + px[2] as u16 * w2 + 128) >> 8) as u8;
            }
        }
    }

    #[arcane]
    fn luma_4bpp_v3(t: X64V3Token, src: &[u8], dst: &mut [u8], rb_w: i32, ga_w: i32) {
        luma_4bpp_row_v3(t, src, dst, rb_w, ga_w);
    }

    #[arcane]
    #[allow(clippy::too_many_arguments)]
    fn luma_4bpp_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
        rb_w: i32,
        ga_w: i32,
    ) {
        strided_copy!(
            |tok, sr, dr| luma_4bpp_row_v3(tok, sr, dr, rb_w, ga_w),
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

    /// 3bpp→gray luma with packed `weights = w0 | (w1 << 8) | (w2 << 16)`.
    #[rite]
    fn luma_3bpp_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8], weights: u32) {
        let w0 = (weights & 0xFF) as u16;
        let w1 = ((weights >> 8) & 0xFF) as u16;
        let w2 = ((weights >> 16) & 0xFF) as u16;
        for (px, d) in src.as_chunks::<3>().0.iter().zip(dst.iter_mut()) {
            *d = ((px[0] as u16 * w0 + px[1] as u16 * w1 + px[2] as u16 * w2 + 128) >> 8) as u8;
        }
    }

    #[arcane]
    fn luma_3bpp_v3(t: X64V3Token, src: &[u8], dst: &mut [u8], weights: u32) {
        luma_3bpp_row_v3(t, src, dst, weights);
    }

    #[arcane]
    #[allow(clippy::too_many_arguments)]
    fn luma_3bpp_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
        weights: u32,
    ) {
        strided_copy!(
            |tok, sr, dr| luma_3bpp_row_v3(tok, sr, dr, weights),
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

    macro_rules! luma_v3_wrappers {
        (
            $r:expr, $g:expr, $b:expr;
            $rgb_impl:ident, $rgb_strided:ident;
            $bgr_impl:ident, $bgr_strided:ident;
            $rgba_impl:ident, $rgba_strided:ident;
            $bgra_impl:ident, $bgra_strided:ident;
        ) => {
            #[inline(always)]
            pub(in crate::bytes) fn $rgb_impl(t: X64V3Token, s: &[u8], d: &mut [u8]) {
                luma_3bpp_v3(
                    t,
                    s,
                    d,
                    ($r as u32) | (($g as u32) << 8) | (($b as u32) << 16),
                );
            }
            #[inline(always)]
            pub(in crate::bytes) fn $bgr_impl(t: X64V3Token, s: &[u8], d: &mut [u8]) {
                luma_3bpp_v3(
                    t,
                    s,
                    d,
                    ($b as u32) | (($g as u32) << 8) | (($r as u32) << 16),
                );
            }
            #[inline(always)]
            pub(in crate::bytes) fn $rgba_impl(t: X64V3Token, s: &[u8], d: &mut [u8]) {
                luma_4bpp_v3(t, s, d, ($r as i32) | (($b as i32) << 16), $g as i32);
            }
            #[inline(always)]
            pub(in crate::bytes) fn $bgra_impl(t: X64V3Token, s: &[u8], d: &mut [u8]) {
                luma_4bpp_v3(t, s, d, ($b as i32) | (($r as i32) << 16), $g as i32);
            }
            #[inline(always)]
            pub(in crate::bytes) fn $rgb_strided(
                t: X64V3Token,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                luma_3bpp_strided_v3(
                    t,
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
                t: X64V3Token,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                luma_3bpp_strided_v3(
                    t,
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
                t: X64V3Token,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                luma_4bpp_strided_v3(
                    t,
                    src,
                    dst,
                    w,
                    h,
                    ss,
                    ds,
                    ($r as i32) | (($b as i32) << 16),
                    $g as i32,
                );
            }
            #[inline(always)]
            pub(in crate::bytes) fn $bgra_strided(
                t: X64V3Token,
                src: &[u8],
                dst: &mut [u8],
                w: usize,
                h: usize,
                ss: usize,
                ds: usize,
            ) {
                luma_4bpp_strided_v3(
                    t,
                    src,
                    dst,
                    w,
                    h,
                    ss,
                    ds,
                    ($b as i32) | (($r as i32) << 16),
                    $g as i32,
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

    // Gray layout arcane contiguous wrappers
    #[arcane]
    pub(in crate::bytes) fn gray_to_rgb_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        gray_to_rgb_row_v3(t, s, d);
    }
    #[arcane]
    pub(in crate::bytes) fn gray_alpha_to_rgb_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        gray_alpha_to_rgb_row_v3(t, s, d);
    }
    #[arcane]
    pub(in crate::bytes) fn gray_to_gray_alpha_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        gray_to_gray_alpha_row_v3(t, s, d);
    }
    #[arcane]
    pub(in crate::bytes) fn gray_alpha_to_gray_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        gray_alpha_to_gray_row_v3(t, s, d);
    }

    // Depth and gray layout strided wrappers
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
    #[arcane]
    pub(in crate::bytes) fn gray_to_rgb_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(gray_to_rgb_row_v3, t, src, dst, w, h, ss, ds, 1, 3);
    }
    #[arcane]
    pub(in crate::bytes) fn gray_alpha_to_rgb_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(gray_alpha_to_rgb_row_v3, t, src, dst, w, h, ss, ds, 2, 3);
    }
    #[arcane]
    pub(in crate::bytes) fn gray_to_gray_alpha_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(gray_to_gray_alpha_row_v3, t, src, dst, w, h, ss, ds, 1, 2);
    }
    #[arcane]
    pub(in crate::bytes) fn gray_alpha_to_gray_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(gray_alpha_to_gray_row_v3, t, src, dst, w, h, ss, ds, 2, 1);
    }
}

pub(super) use sample_ops::*;
