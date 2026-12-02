use archmage::prelude::*;

use super::swap_br_pixel;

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

// Aligns `load_rgb24_lanes` (`lo = s[0..16]`, `hi = s[8..24]`) into bytes 0..12 of each lane.
const RGB_ALIGN_PERM_24_AVX: [i8; 32] = [
    0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 7, 0, 0, 0, 7, 0, 0, 0,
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
pub(super) fn swap_br_row_v3(_token: X64V3Token, row: &mut [u8]) {
    let mask = _mm256_loadu_si256(&BR_SHUF_MASK_AVX);
    let (chunks, rem) = row.as_chunks_mut::<32>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(chunk);
        let shuffled = _mm256_shuffle_epi8(v, mask);
        _mm256_storeu_si256(chunk, shuffled);
    }
    let rem_px = rem.as_chunks_mut::<4>().0;
    #[expect(
        clippy::needless_range_loop,
        reason = "index counter exposes <8 bound to ScalarEvolution for branchless masked tail"
    )]
    for j in 0..rem_px.len() {
        rem_px[j] = swap_br_pixel(rem_px[j]);
    }
}

#[rite]
pub(super) fn copy_swap_br_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let mask = _mm256_loadu_si256(&BR_SHUF_MASK_AVX);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<32>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        let shuffled = _mm256_shuffle_epi8(v, mask);
        _mm256_storeu_si256(d, shuffled);
    }
    let s_px = s_rem.as_chunks::<4>().0;
    let d_px = d_rem.as_chunks_mut::<4>().0;
    for (s, d) in s_px.iter().zip(d_px.iter_mut()) {
        *d = swap_br_pixel(*s);
    }
}

#[rite]
pub(super) fn fill_alpha_row_v3(_token: X64V3Token, row: &mut [u8]) {
    let alpha = _mm256_loadu_si256(&ALPHA_FF_MASK_AVX);
    let (chunks, rem) = row.as_chunks_mut::<32>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(chunk);
        let result = _mm256_or_si256(v, alpha);
        _mm256_storeu_si256(chunk, result);
    }
    let rem_px = rem.as_chunks_mut::<4>().0;
    #[expect(
        clippy::needless_range_loop,
        reason = "index counter exposes <8 bound to ScalarEvolution for branchless masked tail"
    )]
    for j in 0..rem_px.len() {
        let v = u32::from_ne_bytes(rem_px[j]);
        rem_px[j] = (v | 0xFF00_0000).to_ne_bytes();
    }
}

#[rite]
#[inline(always)]
fn expand_rgb_3to4_blocks_v3(
    _token: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    shuf_tbl: &[i8; 32],
    alpha_tbl: &[i8; 32],
) -> usize {
    let perm0 = _mm256_loadu_si256(&RGB_ALIGN_PERM_AVX);
    let perm3 = _mm256_loadu_si256(&RGB_ALIGN_PERM_TAIL32_AVX);
    let perm24 = _mm256_loadu_si256(&RGB_ALIGN_PERM_24_AVX);
    let shuf = _mm256_loadu_si256(shuf_tbl);
    let alpha = _mm256_loadu_si256(alpha_tbl);

    let (s96, _) = src.as_chunks::<96>();
    let (d128, _) = dst.as_chunks_mut::<128>();
    let quad_blocks = s96.len().min(d128.len());
    for (s, d) in s96.iter().zip(d128.iter_mut()) {
        let s0: &[u8; 32] = s[0..32].try_into().unwrap();
        let s1: &[u8; 32] = s[24..56].try_into().unwrap();
        let s2: &[u8; 32] = s[48..80].try_into().unwrap();
        let s3: &[u8; 32] = s[64..96].try_into().unwrap();
        let (d0, d_rest) = d.split_first_chunk_mut::<32>().unwrap();
        let (d1, d_rest) = d_rest.split_first_chunk_mut::<32>().unwrap();
        let (d2, d_rest) = d_rest.split_first_chunk_mut::<32>().unwrap();
        let d3: &mut [u8; 32] = d_rest.try_into().unwrap();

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

    let mut done8 = quad_blocks * 4;
    if let (Some(sr), Some(dr)) = (
        src.get(quad_blocks * 96..),
        dst.get_mut(quad_blocks * 128..),
    ) {
        let (s24, _) = sr.as_chunks::<24>();
        let (d32, _) = dr.as_chunks_mut::<32>();
        for (s, d) in s24.iter().zip(d32.iter_mut()).take(3) {
            let lo = _mm_loadu_si128(s.first_chunk::<16>().unwrap());
            let hi = _mm_loadu_si128(s.last_chunk::<16>().unwrap());
            let aligned = _mm256_permutevar8x32_epi32(_mm256_set_m128i(hi, lo), perm24);
            let out = _mm256_or_si256(_mm256_shuffle_epi8(aligned, shuf), alpha);
            _mm256_storeu_si256(d, out);
            done8 += 1;
        }
    }
    done8
}

#[rite]
pub(super) fn rgb_to_bgra_row_v3(token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let blocks =
        expand_rgb_3to4_blocks_v3(token, src, dst, &RGB_TO_BGRA_SHUF_AVX, &ALPHA_FF_MASK_AVX);
    if let (Some(sr), Some(dr)) = (src.get(blocks * 24..), dst.get_mut(blocks * 32..)) {
        let s_px = sr.as_chunks::<3>().0;
        let d_px = dr.as_chunks_mut::<4>().0;
        for (s, d) in s_px.iter().zip(d_px.iter_mut()).take(7) {
            *d = (s[2] as u32 | ((s[1] as u32) << 8) | ((s[0] as u32) << 16) | 0xFF00_0000)
                .to_ne_bytes();
        }
    }
}

#[rite]
pub(super) fn rgb_to_rgba_row_v3(token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let blocks =
        expand_rgb_3to4_blocks_v3(token, src, dst, &RGB_TO_RGBA_SHUF_AVX, &ALPHA_FF_MASK_AVX);
    if let (Some(sr), Some(dr)) = (src.get(blocks * 24..), dst.get_mut(blocks * 32..)) {
        let s_px = sr.as_chunks::<3>().0;
        let d_px = dr.as_chunks_mut::<4>().0;
        for (s, d) in s_px.iter().zip(d_px.iter_mut()).take(7) {
            *d = (s[0] as u32 | ((s[1] as u32) << 8) | ((s[2] as u32) << 16) | 0xFF00_0000)
                .to_ne_bytes();
        }
    }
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

// 4→3 strip alpha (keep order): AVX2 pshufb + vpermd pack
#[rite]
pub(super) fn rgba_to_rgb_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let shuf = _mm256_loadu_si256(&RGBA_TO_RGB_SHUF_AVX);
    let pack = _mm256_loadu_si256(&PACK_3X4_PERM_AVX);
    let (s_chunks, _) = src.as_chunks::<32>();
    let (d_chunks, _) = dst.as_chunks_mut::<24>();
    let blocks = s_chunks.len().min(d_chunks.len());
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        let stripped = _mm256_shuffle_epi8(v, shuf);
        let packed = _mm256_permutevar8x32_epi32(stripped, pack);
        let mut tmp = [0u8; 32];
        _mm256_storeu_si256(&mut tmp, packed);
        d.copy_from_slice(&tmp[..24]);
    }
    if let (Some(s_rem), Some(d_rem)) = (src.get(blocks * 32..), dst.get_mut(blocks * 24..)) {
        let s_px = s_rem.as_chunks::<4>().0;
        let d_px = d_rem.as_chunks_mut::<3>().0;
        for (s, d) in s_px.iter().zip(d_px.iter_mut()).take(7) {
            *d = [s[0], s[1], s[2]];
        }
    }
}

// 4→3 strip alpha + swap: BGRA→RGB
#[rite]
pub(super) fn bgra_to_rgb_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let shuf = _mm256_loadu_si256(&BGRA_TO_RGB_SHUF_AVX);
    let pack = _mm256_loadu_si256(&PACK_3X4_PERM_AVX);
    let (s_chunks, _) = src.as_chunks::<32>();
    let (d_chunks, _) = dst.as_chunks_mut::<24>();
    let blocks = s_chunks.len().min(d_chunks.len());
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        let stripped = _mm256_shuffle_epi8(v, shuf);
        let packed = _mm256_permutevar8x32_epi32(stripped, pack);
        let mut tmp = [0u8; 32];
        _mm256_storeu_si256(&mut tmp, packed);
        d.copy_from_slice(&tmp[..24]);
    }
    if let (Some(s_rem), Some(d_rem)) = (src.get(blocks * 32..), dst.get_mut(blocks * 24..)) {
        let s_px = s_rem.as_chunks::<4>().0;
        let d_px = d_rem.as_chunks_mut::<3>().0;
        for (s, d) in s_px.iter().zip(d_px.iter_mut()).take(7) {
            *d = [s[2], s[1], s[0]];
        }
    }
}

// ===========================================================================
// x86-64 AVX2 — ARGB/XRGB rite row implementations
// ===========================================================================

#[rite]
pub(super) fn rotate_left_row_v3(_token: X64V3Token, row: &mut [u8]) {
    let mask = _mm256_loadu_si256(&ROTATE_LEFT_SHUF_AVX);
    let (chunks, rem) = row.as_chunks_mut::<32>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(chunk);
        let shuffled = _mm256_shuffle_epi8(v, mask);
        _mm256_storeu_si256(chunk, shuffled);
    }
    let rem_px = rem.as_chunks_mut::<4>().0;
    #[expect(
        clippy::needless_range_loop,
        reason = "index counter exposes <8 bound to ScalarEvolution for branchless masked tail"
    )]
    for j in 0..rem_px.len() {
        rem_px[j] = u32::from_le_bytes(rem_px[j]).rotate_right(8).to_le_bytes();
    }
}

#[rite]
pub(super) fn copy_rotate_left_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let mask = _mm256_loadu_si256(&ROTATE_LEFT_SHUF_AVX);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<32>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        let shuffled = _mm256_shuffle_epi8(v, mask);
        _mm256_storeu_si256(d, shuffled);
    }
    let s_px = s_rem.as_chunks::<4>().0;
    let d_px = d_rem.as_chunks_mut::<4>().0;
    for (s, d) in s_px.iter().zip(d_px.iter_mut()) {
        *d = u32::from_le_bytes(*s).rotate_right(8).to_le_bytes();
    }
}

#[rite]
pub(super) fn rotate_right_row_v3(_token: X64V3Token, row: &mut [u8]) {
    let mask = _mm256_loadu_si256(&ROTATE_RIGHT_SHUF_AVX);
    let (chunks, rem) = row.as_chunks_mut::<32>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(chunk);
        let shuffled = _mm256_shuffle_epi8(v, mask);
        _mm256_storeu_si256(chunk, shuffled);
    }
    let rem_px = rem.as_chunks_mut::<4>().0;
    #[expect(
        clippy::needless_range_loop,
        reason = "index counter exposes <8 bound to ScalarEvolution for branchless masked tail"
    )]
    for j in 0..rem_px.len() {
        rem_px[j] = u32::from_le_bytes(rem_px[j]).rotate_left(8).to_le_bytes();
    }
}

#[rite]
pub(super) fn copy_rotate_right_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let mask = _mm256_loadu_si256(&ROTATE_RIGHT_SHUF_AVX);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<32>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        let shuffled = _mm256_shuffle_epi8(v, mask);
        _mm256_storeu_si256(d, shuffled);
    }
    let s_px = s_rem.as_chunks::<4>().0;
    let d_px = d_rem.as_chunks_mut::<4>().0;
    for (s, d) in s_px.iter().zip(d_px.iter_mut()) {
        *d = u32::from_le_bytes(*s).rotate_left(8).to_le_bytes();
    }
}

#[rite]
pub(super) fn reverse_4bpp_row_v3(_token: X64V3Token, row: &mut [u8]) {
    let mask = _mm256_loadu_si256(&REVERSE_4BPP_SHUF_AVX);
    let (chunks, rem) = row.as_chunks_mut::<32>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(chunk);
        let shuffled = _mm256_shuffle_epi8(v, mask);
        _mm256_storeu_si256(chunk, shuffled);
    }
    let rem_px = rem.as_chunks_mut::<4>().0;
    #[expect(
        clippy::needless_range_loop,
        reason = "index counter exposes <8 bound to ScalarEvolution for branchless masked tail"
    )]
    for j in 0..rem_px.len() {
        rem_px[j] = u32::from_ne_bytes(rem_px[j]).swap_bytes().to_ne_bytes();
    }
}

#[rite]
pub(super) fn copy_reverse_4bpp_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let mask = _mm256_loadu_si256(&REVERSE_4BPP_SHUF_AVX);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<32>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        let shuffled = _mm256_shuffle_epi8(v, mask);
        _mm256_storeu_si256(d, shuffled);
    }
    let s_px = s_rem.as_chunks::<4>().0;
    let d_px = d_rem.as_chunks_mut::<4>().0;
    for (s, d) in s_px.iter().zip(d_px.iter_mut()) {
        *d = u32::from_ne_bytes(*s).swap_bytes().to_ne_bytes();
    }
}

#[rite]
pub(super) fn fill_alpha_first_row_v3(_token: X64V3Token, row: &mut [u8]) {
    let alpha = _mm256_loadu_si256(&ALPHA_FIRST_MASK_AVX);
    let (chunks, rem) = row.as_chunks_mut::<32>();
    for chunk in chunks {
        let v = _mm256_loadu_si256(chunk);
        let result = _mm256_or_si256(v, alpha);
        _mm256_storeu_si256(chunk, result);
    }
    let rem_px = rem.as_chunks_mut::<4>().0;
    #[expect(
        clippy::needless_range_loop,
        reason = "index counter exposes <8 bound to ScalarEvolution for branchless masked tail"
    )]
    for j in 0..rem_px.len() {
        rem_px[j][0] = 0xFF;
    }
}

#[rite]
pub(super) fn rgb_to_argb_row_v3(token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let blocks = expand_rgb_3to4_blocks_v3(
        token,
        src,
        dst,
        &RGB_TO_ARGB_SHUF_AVX,
        &ALPHA_FIRST_MASK_AVX,
    );
    if let (Some(sr), Some(dr)) = (src.get(blocks * 24..), dst.get_mut(blocks * 32..)) {
        let s_px = sr.as_chunks::<3>().0;
        let d_px = dr.as_chunks_mut::<4>().0;
        for (s, d) in s_px.iter().zip(d_px.iter_mut()).take(7) {
            *d = (0xFFu32 | ((s[0] as u32) << 8) | ((s[1] as u32) << 16) | ((s[2] as u32) << 24))
                .to_le_bytes();
        }
    }
}

#[rite]
pub(super) fn rgb_to_abgr_row_v3(token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let blocks = expand_rgb_3to4_blocks_v3(
        token,
        src,
        dst,
        &RGB_TO_ABGR_SHUF_AVX,
        &ALPHA_FIRST_MASK_AVX,
    );
    if let (Some(sr), Some(dr)) = (src.get(blocks * 24..), dst.get_mut(blocks * 32..)) {
        let s_px = sr.as_chunks::<3>().0;
        let d_px = dr.as_chunks_mut::<4>().0;
        for (s, d) in s_px.iter().zip(d_px.iter_mut()).take(7) {
            *d = (0xFFu32 | ((s[2] as u32) << 8) | ((s[1] as u32) << 16) | ((s[0] as u32) << 24))
                .to_le_bytes();
        }
    }
}

#[rite]
pub(super) fn argb_to_rgb_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let shuf = _mm256_loadu_si256(&ARGB_TO_RGB_SHUF_AVX);
    let pack = _mm256_loadu_si256(&PACK_3X4_PERM_AVX);
    let (s_chunks, _) = src.as_chunks::<32>();
    let (d_chunks, _) = dst.as_chunks_mut::<24>();
    let blocks = s_chunks.len().min(d_chunks.len());
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        let stripped = _mm256_shuffle_epi8(v, shuf);
        let packed = _mm256_permutevar8x32_epi32(stripped, pack);
        let mut tmp = [0u8; 32];
        _mm256_storeu_si256(&mut tmp, packed);
        d.copy_from_slice(&tmp[..24]);
    }
    if let (Some(s_rem), Some(d_rem)) = (src.get(blocks * 32..), dst.get_mut(blocks * 24..)) {
        let s_px = s_rem.as_chunks::<4>().0;
        let d_px = d_rem.as_chunks_mut::<3>().0;
        for (s, d) in s_px.iter().zip(d_px.iter_mut()).take(7) {
            *d = [s[1], s[2], s[3]];
        }
    }
}

#[rite]
pub(super) fn argb_to_bgr_row_v3(_token: X64V3Token, src: &[u8], dst: &mut [u8]) {
    let shuf = _mm256_loadu_si256(&ARGB_TO_BGR_SHUF_AVX);
    let pack = _mm256_loadu_si256(&PACK_3X4_PERM_AVX);
    let (s_chunks, _) = src.as_chunks::<32>();
    let (d_chunks, _) = dst.as_chunks_mut::<24>();
    let blocks = s_chunks.len().min(d_chunks.len());
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = _mm256_loadu_si256(s);
        let stripped = _mm256_shuffle_epi8(v, shuf);
        let packed = _mm256_permutevar8x32_epi32(stripped, pack);
        let mut tmp = [0u8; 32];
        _mm256_storeu_si256(&mut tmp, packed);
        d.copy_from_slice(&tmp[..24]);
    }
    if let (Some(s_rem), Some(d_rem)) = (src.get(blocks * 32..), dst.get_mut(blocks * 24..)) {
        let s_px = s_rem.as_chunks::<4>().0;
        let d_px = d_rem.as_chunks_mut::<3>().0;
        for (s, d) in s_px.iter().zip(d_px.iter_mut()).take(7) {
            *d = [s[3], s[2], s[1]];
        }
    }
}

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

#[arcane]
pub(super) fn swap_br_impl_v3(t: X64V3Token, b: &mut [u8]) {
    swap_br_row_v3(t, b);
}
#[arcane]
pub(super) fn copy_swap_br_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    copy_swap_br_row_v3(t, s, d);
}
#[arcane]
pub(super) fn fill_alpha_impl_v3(t: X64V3Token, b: &mut [u8]) {
    fill_alpha_row_v3(t, b);
}
#[arcane]
pub(super) fn rgb_to_bgra_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    rgb_to_bgra_row_v3(t, s, d);
}
#[arcane]
pub(super) fn rgb_to_rgba_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    rgb_to_rgba_row_v3(t, s, d);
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
#[arcane]
pub(super) fn rgba_to_rgb_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    rgba_to_rgb_row_v3(t, s, d);
}
#[arcane]
pub(super) fn bgra_to_rgb_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    bgra_to_rgb_row_v3(t, s, d);
}
#[arcane]
pub(super) fn rotate_left_impl_v3(t: X64V3Token, b: &mut [u8]) {
    rotate_left_row_v3(t, b);
}
#[arcane]
pub(super) fn copy_rotate_left_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    copy_rotate_left_row_v3(t, s, d);
}
#[arcane]
pub(super) fn rotate_right_impl_v3(t: X64V3Token, b: &mut [u8]) {
    rotate_right_row_v3(t, b);
}
#[arcane]
pub(super) fn copy_rotate_right_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    copy_rotate_right_row_v3(t, s, d);
}
#[arcane]
pub(super) fn reverse_4bpp_impl_v3(t: X64V3Token, b: &mut [u8]) {
    reverse_4bpp_row_v3(t, b);
}
#[arcane]
pub(super) fn copy_reverse_4bpp_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    copy_reverse_4bpp_row_v3(t, s, d);
}
#[arcane]
pub(super) fn fill_alpha_first_impl_v3(t: X64V3Token, b: &mut [u8]) {
    fill_alpha_first_row_v3(t, b);
}
#[arcane]
pub(super) fn rgb_to_argb_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    rgb_to_argb_row_v3(t, s, d);
}
#[arcane]
pub(super) fn rgb_to_abgr_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    rgb_to_abgr_row_v3(t, s, d);
}
#[arcane]
pub(super) fn argb_to_rgb_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    argb_to_rgb_row_v3(t, s, d);
}
#[arcane]
pub(super) fn argb_to_bgr_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
    argb_to_bgr_row_v3(t, s, d);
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

#[arcane]
pub(super) fn swap_br_strided_v3(t: X64V3Token, buf: &mut [u8], w: usize, h: usize, stride: usize) {
    strided_inplace!(swap_br_row_v3, t, buf, w, h, stride, 4);
}
#[arcane]
pub(super) fn copy_swap_br_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(copy_swap_br_row_v3, t, src, dst, w, h, ss, ds, 4, 4);
}
#[arcane]
pub(super) fn fill_alpha_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(fill_alpha_row_v3, t, buf, w, h, stride, 4);
}
#[arcane]
pub(super) fn rgb_to_bgra_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(rgb_to_bgra_row_v3, t, src, dst, w, h, ss, ds, 3, 4);
}
#[arcane]
pub(super) fn rgb_to_rgba_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(rgb_to_rgba_row_v3, t, src, dst, w, h, ss, ds, 3, 4);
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
#[arcane]
pub(super) fn rgba_to_rgb_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(rgba_to_rgb_row_v3, t, src, dst, w, h, ss, ds, 4, 3);
}
#[arcane]
pub(super) fn bgra_to_rgb_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(bgra_to_rgb_row_v3, t, src, dst, w, h, ss, ds, 4, 3);
}

// ===========================================================================
// x86-64 ARGB/XRGB arcane strided wrappers
// ===========================================================================

#[arcane]
pub(super) fn rotate_left_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(rotate_left_row_v3, t, buf, w, h, stride, 4);
}
#[arcane]
pub(super) fn copy_rotate_left_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(copy_rotate_left_row_v3, t, src, dst, w, h, ss, ds, 4, 4);
}
#[arcane]
pub(super) fn rotate_right_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(rotate_right_row_v3, t, buf, w, h, stride, 4);
}
#[arcane]
pub(super) fn copy_rotate_right_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(copy_rotate_right_row_v3, t, src, dst, w, h, ss, ds, 4, 4);
}
#[arcane]
pub(super) fn reverse_4bpp_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(reverse_4bpp_row_v3, t, buf, w, h, stride, 4);
}
#[arcane]
pub(super) fn copy_reverse_4bpp_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(copy_reverse_4bpp_row_v3, t, src, dst, w, h, ss, ds, 4, 4);
}
#[arcane]
pub(super) fn fill_alpha_first_strided_v3(
    t: X64V3Token,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(fill_alpha_first_row_v3, t, buf, w, h, stride, 4);
}
#[arcane]
pub(super) fn rgb_to_argb_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(rgb_to_argb_row_v3, t, src, dst, w, h, ss, ds, 3, 4);
}
#[arcane]
pub(super) fn rgb_to_abgr_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(rgb_to_abgr_row_v3, t, src, dst, w, h, ss, ds, 3, 4);
}
#[arcane]
pub(super) fn argb_to_rgb_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(argb_to_rgb_row_v3, t, src, dst, w, h, ss, ds, 4, 3);
}
#[arcane]
pub(super) fn argb_to_bgr_strided_v3(
    t: X64V3Token,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(argb_to_bgr_row_v3, t, src, dst, w, h, ss, ds, 4, 3);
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
// Experimental: depth, luma, premul (feature = "experimental")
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

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn convert_u8_to_f32_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let scale = _mm256_set1_ps(1.0 / 255.0);
        let n = src.len().min(dst.len() / 4);
        let (s_chunks, s_rem) = src[..n].as_chunks::<8>();
        let (d_chunks, d_rem) = dst[..n * 4].as_chunks_mut::<32>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let mut tmp = [0u8; 16];
            tmp[..8].copy_from_slice(s);
            let v = _mm_loadu_si128(&tmp);
            let wide32 = _mm256_cvtepu8_epi32(v);
            let floats = _mm256_cvtepi32_ps(wide32);
            let result = _mm256_mul_ps(floats, scale);
            _mm256_storeu_si256(d, _mm256_castps_si256(result));
        }
        for (&s, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
            *d = (s as f32 * (1.0 / 255.0)).to_ne_bytes();
        }
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn convert_f32_to_u8_row_v3(t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        use magetypes::simd::generic::f32x8 as V;
        const CFG: u32 = magetypes::numerics::IntConvert::new().in_range().bits();
        let n = (src.len() / 4).min(dst.len());
        let (blocks, tail) = src[..n * 4].as_chunks::<32>();
        let (d_blocks, d_tail) = dst[..n].as_chunks_mut::<8>();
        let zero = V::zero_t(t);
        let one = V::splat_t(t, 1.0);
        let scale = V::splat_t(t, 255.0);
        for (src, dst) in blocks.iter().zip(d_blocks) {
            let v = V::from_raw_t(t, _mm256_castsi256_ps(_mm256_loadu_si256(src)));
            let clamped = v.max_fast(zero).min_fast(one);
            let converted = (clamped * scale).to_u8_with::<CFG>();
            dst.copy_from_slice(bytemuck::bytes_of(&converted));
        }
        super::super::scalar::convert_f32_to_u8_row_scalar(archmage::ScalarToken, tail, d_tail);
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn convert_u16_to_f32_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let scale = _mm256_set1_ps(1.0 / 65535.0);
        let n = (src.len() / 2).min(dst.len() / 4);
        let (s_chunks, s_rem) = src[..n * 2].as_chunks::<16>();
        let (d_chunks, d_rem) = dst[..n * 4].as_chunks_mut::<32>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let v = _mm_loadu_si128(s);
            let wide32 = _mm256_cvtepu16_epi32(v);
            let floats = _mm256_cvtepi32_ps(wide32);
            let result = _mm256_mul_ps(floats, scale);
            _mm256_storeu_si256(d, _mm256_castps_si256(result));
        }
        for (s, d) in s_rem
            .as_chunks::<2>()
            .0
            .iter()
            .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
        {
            let v = u16::from_ne_bytes(*s);
            *d = (v as f32 * (1.0 / 65535.0)).to_ne_bytes();
        }
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn convert_f32_to_u16_row_v3(t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        use magetypes::simd::generic::f32x8 as V;
        const CFG: u32 = magetypes::numerics::IntConvert::new().in_range().bits();
        let n = (src.len() / 4).min(dst.len() / 2);
        let (blocks, tail) = src[..n * 4].as_chunks::<32>();
        let (d_blocks, d_tail) = dst[..n * 2].as_chunks_mut::<16>();
        let zero = V::zero_t(t);
        let one = V::splat_t(t, 1.0);
        let scale = V::splat_t(t, 65535.0);
        for (src, dst) in blocks.iter().zip(d_blocks) {
            let v = V::from_raw_t(t, _mm256_castsi256_ps(_mm256_loadu_si256(src)));
            let clamped = v.max_fast(zero).min_fast(one);
            let converted = (clamped * scale).to_u16_with::<CFG>();
            dst.copy_from_slice(bytemuck::bytes_of(&converted));
        }
        super::super::scalar::convert_f32_to_u16_row_scalar(archmage::ScalarToken, tail, d_tail);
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
        ($matrix:ident, $r:expr, $g:expr, $b:expr) => {
            paste::paste! {
                #[arcane]
                pub(in crate::bytes) fn [<rgb_to_gray_ $matrix _impl_v3>](t: X64V3Token, s: &[u8], d: &mut [u8]) {
                    luma_3bpp_row_v3(t, s, d, $r, $g, $b);
                }
                #[arcane]
                pub(in crate::bytes) fn [<bgr_to_gray_ $matrix _impl_v3>](t: X64V3Token, s: &[u8], d: &mut [u8]) {
                    luma_3bpp_row_v3(t, s, d, $b, $g, $r);
                }
                #[arcane]
                pub(in crate::bytes) fn [<rgba_to_gray_ $matrix _impl_v3>](t: X64V3Token, s: &[u8], d: &mut [u8]) {
                    luma_4bpp_row_v3(t, s, d, $r, $g, $b);
                }
                #[arcane]
                pub(in crate::bytes) fn [<bgra_to_gray_ $matrix _impl_v3>](t: X64V3Token, s: &[u8], d: &mut [u8]) {
                    luma_4bpp_row_v3(t, s, d, $b, $g, $r);
                }
                #[arcane]
                pub(in crate::bytes) fn [<rgb_to_gray_ $matrix _strided_v3>](
                    t: X64V3Token, src: &[u8], dst: &mut [u8], w: usize, h: usize, ss: usize, ds: usize,
                ) {
                    strided_copy!(|tok, sr, dr| luma_3bpp_row_v3(tok, sr, dr, $r, $g, $b), t, src, dst, w, h, ss, ds, 3, 1);
                }
                #[arcane]
                pub(in crate::bytes) fn [<bgr_to_gray_ $matrix _strided_v3>](
                    t: X64V3Token, src: &[u8], dst: &mut [u8], w: usize, h: usize, ss: usize, ds: usize,
                ) {
                    strided_copy!(|tok, sr, dr| luma_3bpp_row_v3(tok, sr, dr, $b, $g, $r), t, src, dst, w, h, ss, ds, 3, 1);
                }
                #[arcane]
                pub(in crate::bytes) fn [<rgba_to_gray_ $matrix _strided_v3>](
                    t: X64V3Token, src: &[u8], dst: &mut [u8], w: usize, h: usize, ss: usize, ds: usize,
                ) {
                    strided_copy!(|tok, sr, dr| luma_4bpp_row_v3(tok, sr, dr, $r, $g, $b), t, src, dst, w, h, ss, ds, 4, 1);
                }
                #[arcane]
                pub(in crate::bytes) fn [<bgra_to_gray_ $matrix _strided_v3>](
                    t: X64V3Token, src: &[u8], dst: &mut [u8], w: usize, h: usize, ss: usize, ds: usize,
                ) {
                    strided_copy!(|tok, sr, dr| luma_4bpp_row_v3(tok, sr, dr, $b, $g, $r), t, src, dst, w, h, ss, ds, 4, 1);
                }
            }
        };
    }

    luma_v3_wrappers!(bt709, 54, 183, 19);
    luma_v3_wrappers!(bt601, 77, 150, 29);
    luma_v3_wrappers!(bt2020, 67, 174, 15);

    // -----------------------------------------------------------------------
    // f32 alpha premultiplication — AVX2 rite row implementations
    // -----------------------------------------------------------------------

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn premul_f32_row_v3(_t: X64V3Token, buf: &mut [u8]) {
        let (chunks, rem) = buf.as_chunks_mut::<32>();
        for chunk in chunks {
            let v = _mm256_castsi256_ps(_mm256_loadu_si256(chunk));
            let alpha = _mm256_permute_ps::<0xFF>(v);
            let premul = _mm256_mul_ps(v, alpha);
            let result = _mm256_blend_ps::<0b1000_1000>(premul, v);
            _mm256_storeu_si256(chunk, _mm256_castps_si256(result));
        }
        for px in rem.as_chunks_mut::<16>().0 {
            let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
            let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
            let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
            let a = f32::from_ne_bytes([px[12], px[13], px[14], px[15]]);
            px[0..4].copy_from_slice(&(r * a).to_ne_bytes());
            px[4..8].copy_from_slice(&(g * a).to_ne_bytes());
            px[8..12].copy_from_slice(&(b * a).to_ne_bytes());
        }
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn premul_f32_copy_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let n = src.len().min(dst.len());
        let (s_chunks, s_rem) = src[..n].as_chunks::<32>();
        let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<32>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let v = _mm256_castsi256_ps(_mm256_loadu_si256(s));
            let alpha = _mm256_permute_ps::<0xFF>(v);
            let premul = _mm256_mul_ps(v, alpha);
            let result = _mm256_blend_ps::<0b1000_1000>(premul, v);
            _mm256_storeu_si256(d, _mm256_castps_si256(result));
        }
        for (s, d) in s_rem
            .as_chunks::<16>()
            .0
            .iter()
            .zip(d_rem.as_chunks_mut::<16>().0.iter_mut())
        {
            let r = f32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
            let g = f32::from_ne_bytes([s[4], s[5], s[6], s[7]]);
            let b = f32::from_ne_bytes([s[8], s[9], s[10], s[11]]);
            let a = f32::from_ne_bytes([s[12], s[13], s[14], s[15]]);
            d[0..4].copy_from_slice(&(r * a).to_ne_bytes());
            d[4..8].copy_from_slice(&(g * a).to_ne_bytes());
            d[8..12].copy_from_slice(&(b * a).to_ne_bytes());
            d[12..16].copy_from_slice(&a.to_ne_bytes());
        }
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn unpremul_f32_row_v3(_t: X64V3Token, buf: &mut [u8]) {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let (chunks, rem) = buf.as_chunks_mut::<32>();
        for chunk in chunks {
            let v = _mm256_castsi256_ps(_mm256_loadu_si256(chunk));
            let alpha = _mm256_permute_ps::<0xFF>(v);
            let zero_mask = _mm256_cmp_ps::<0>(alpha, zero); // _CMP_EQ_OQ
            let inv_alpha = _mm256_div_ps(one, alpha);
            let unpremul = _mm256_mul_ps(v, inv_alpha);
            let blended = _mm256_blend_ps::<0b1000_1000>(unpremul, v);
            let result = _mm256_andnot_ps(zero_mask, blended);
            _mm256_storeu_si256(chunk, _mm256_castps_si256(result));
        }
        for px in rem.as_chunks_mut::<16>().0 {
            let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
            let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
            let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
            let a = f32::from_ne_bytes([px[12], px[13], px[14], px[15]]);
            if a == 0.0 {
                px.fill(0);
            } else {
                let inv_a = 1.0 / a;
                px[0..4].copy_from_slice(&(r * inv_a).to_ne_bytes());
                px[4..8].copy_from_slice(&(g * inv_a).to_ne_bytes());
                px[8..12].copy_from_slice(&(b * inv_a).to_ne_bytes());
            }
        }
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn unpremul_f32_copy_row_v3(_t: X64V3Token, src: &[u8], dst: &mut [u8]) {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let n = src.len().min(dst.len());
        let (s_chunks, s_rem) = src[..n].as_chunks::<32>();
        let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<32>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let v = _mm256_castsi256_ps(_mm256_loadu_si256(s));
            let alpha = _mm256_permute_ps::<0xFF>(v);
            let zero_mask = _mm256_cmp_ps::<0>(alpha, zero);
            let inv_alpha = _mm256_div_ps(one, alpha);
            let unpremul = _mm256_mul_ps(v, inv_alpha);
            let blended = _mm256_blend_ps::<0b1000_1000>(unpremul, v);
            let result = _mm256_andnot_ps(zero_mask, blended);
            _mm256_storeu_si256(d, _mm256_castps_si256(result));
        }
        for (s, d) in s_rem
            .as_chunks::<16>()
            .0
            .iter()
            .zip(d_rem.as_chunks_mut::<16>().0.iter_mut())
        {
            let r = f32::from_ne_bytes([s[0], s[1], s[2], s[3]]);
            let g = f32::from_ne_bytes([s[4], s[5], s[6], s[7]]);
            let b = f32::from_ne_bytes([s[8], s[9], s[10], s[11]]);
            let a = f32::from_ne_bytes([s[12], s[13], s[14], s[15]]);
            if a == 0.0 {
                d.fill(0);
            } else {
                let inv_a = 1.0 / a;
                d[0..4].copy_from_slice(&(r * inv_a).to_ne_bytes());
                d[4..8].copy_from_slice(&(g * inv_a).to_ne_bytes());
                d[8..12].copy_from_slice(&(b * inv_a).to_ne_bytes());
                d[12..16].copy_from_slice(&a.to_ne_bytes());
            }
        }
    }

    // Premul arcane contiguous wrappers
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn premul_f32_impl_v3(t: X64V3Token, b: &mut [u8]) {
        premul_f32_row_v3(t, b);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn premul_f32_copy_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        premul_f32_copy_row_v3(t, s, d);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn unpremul_f32_impl_v3(t: X64V3Token, b: &mut [u8]) {
        unpremul_f32_row_v3(t, b);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn unpremul_f32_copy_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        unpremul_f32_copy_row_v3(t, s, d);
    }

    // Premul arcane strided wrappers
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn premul_f32_strided_v3(
        t: X64V3Token,
        buf: &mut [u8],
        w: usize,
        h: usize,
        stride: usize,
    ) {
        strided_inplace!(premul_f32_row_v3, t, buf, w, h, stride, 16);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn premul_f32_copy_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(premul_f32_copy_row_v3, t, src, dst, w, h, ss, ds, 16, 16);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn unpremul_f32_strided_v3(
        t: X64V3Token,
        buf: &mut [u8],
        w: usize,
        h: usize,
        stride: usize,
    ) {
        strided_inplace!(unpremul_f32_row_v3, t, buf, w, h, stride, 16);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn unpremul_f32_copy_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(unpremul_f32_copy_row_v3, t, src, dst, w, h, ss, ds, 16, 16);
    }

    // Depth conversion arcane contiguous wrappers
    #[arcane]
    pub(in crate::bytes) fn convert_u8_to_u16_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        convert_u8_to_u16_row_v3(t, s, d);
    }
    #[arcane]
    pub(in crate::bytes) fn convert_u16_to_u8_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        convert_u16_to_u8_row_v3(t, s, d);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn convert_u8_to_f32_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        convert_u8_to_f32_row_v3(t, s, d);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn convert_f32_to_u8_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        convert_f32_to_u8_row_v3(t, s, d);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn convert_u16_to_f32_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        convert_u16_to_f32_row_v3(t, s, d);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn convert_f32_to_u16_impl_v3(t: X64V3Token, s: &[u8], d: &mut [u8]) {
        convert_f32_to_u16_row_v3(t, s, d);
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
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn convert_u8_to_f32_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(convert_u8_to_f32_row_v3, t, src, dst, w, h, ss, ds, 1, 4);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn convert_f32_to_u8_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(convert_f32_to_u8_row_v3, t, src, dst, w, h, ss, ds, 4, 1);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn convert_u16_to_f32_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(convert_u16_to_f32_row_v3, t, src, dst, w, h, ss, ds, 2, 4);
    }
    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn convert_f32_to_u16_strided_v3(
        t: X64V3Token,
        src: &[u8],
        dst: &mut [u8],
        w: usize,
        h: usize,
        ss: usize,
        ds: usize,
    ) {
        strided_copy!(convert_f32_to_u16_row_v3, t, src, dst, w, h, ss, ds, 4, 2);
    }
}

pub(super) use sample_ops::*;
