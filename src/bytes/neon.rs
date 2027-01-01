use archmage::prelude::*;

// ===========================================================================
// ARM NEON — rite row implementations
//
// Cross-bpp operations (3↔4 channel, 3bpp copy+swap) are intentionally
// omitted: LLVM's autovectorizer generates faster code than explicit
// vld3q/vld4q/vst3q/vst4q structure loads on all tested aarch64 platforms
// (Ampere, Apple Silicon, Snapdragon). Those ops dispatch directly to scalar.
//
// RE-VERIFIED 2026-07-29 on Apple Silicon, and the REASON is memory bandwidth,
// not instruction throughput — which is worth stating, because the in-place
// kernels below use exactly these structure ops and win big, so the rule looks
// self-contradictory without it. Measured (benches/kernel_tiers.rs, 1 MP,
// neon vs forced scalar):
//
//   rgb_to_bgr_inplace   47.2 -> 302.1 us   6.40x   (in-place, half the traffic)
//   rgba_to_bgra         70.6 -> 267.1 us   3.78x   (u32 swizzle, no structure ops)
//   rgb_to_bgr  (copy)   52.9 -> 52.9 us    1.00x
//   rgb_to_rgba          60.9 -> 60.9 us    1.00x
//   rgba_to_rgb         115.4 -> 115.1 us   1.00x
//
// A real vld3q/vst3q arm was written for the copy variant `copy_swap_bgr` and
// measured 0.99x — live and correct (poisoning it fails
// `permutation_copy_swap_bgr`), just not faster. At ~55 GB/s combined read+write
// the copy kernels are bandwidth-bound, so no instruction-level change can help;
// the in-place twin wins because it moves half the bytes. The arm was reverted
// rather than shipped for zero gain. Do not re-attempt without first showing the
// op is not bandwidth-bound.
//
// RE-VERIFIED 2026-07-28 on Apple M4 Pro (macOS, rustc release, no
// target-cpu=native). Explicit vld4q_u8→vst3q_u8 / vld3q_u8→vst4q_u8 kernels
// were implemented for all nine cross-bpp ops and measured against the
// autovectorized scalar path via `bench_crossbpp_sweep` (SIMD-vs-scalar A/B at
// 64x64 / 256x256 / 1024x1024 / 4096x4096). The structure-load kernels lost at
// every size:
//
//   rgba_to_rgb (4→3):  +2.9% / +1.5% / +1.9% / +1.7% slower
//   rgb_to_rgba (3→4): +27%  / +32%  / +17%  / +7%   slower
//   rgb_to_bgr  (3bpp):  -9% /  tie  / +17%  /  tie
//
// Apple's cores crack vld4q/vst3q into several µops with limited structure
// load/store throughput, while the autovectorized form uses plain vld1q + tbl
// shuffles that dual-issue better. At 1920x1080 these ops are additionally
// single-core memory-bandwidth-bound (~67 GB/s), so all variants converge.
// Do not re-add explicit structure-load kernels here without re-running that
// sweep on the target hardware first.
//
// EXTENDED 2026-08-01 to the gray family. On aarch64, the six gray ops
// (gray_to_rgb, gray_alpha_to_rgb, gray_to_gray_alpha, gray_alpha_to_gray,
// rgb_to_gray_identity, rgba_to_gray_identity) have no NEON arm and dispatch
// to scalar (four of them have explicit AVX2 and Wasm128 kernels). They were
// initially in no benchmark, so they looked like the same "no arm exists" gap
// that turned out to be real in zenblend. They are not on NEON.
// `rgb_to_gray_identity` is the strongest candidate in the family — a PURE
// deinterleave (take every 3rd byte) where vld3q_u8 does the whole job in
// hardware and 2/3 of the loaded data is discarded, so the write side is a
// third of the read side. That is a genuinely different shape from the
// 3->4 / 4->3 / 3bpp ops measured above, which is why it was worth testing
// rather than assuming.
//
// Measured anyway: neon 89.0us vs scalar 87.9us on 1 MP = 0.99x. No gain. The
// rule above therefore covers reductions and pure-deinterleave shapes too, not
// only the same-or-growing-width copies it was originally derived from. The
// kernel was reverted; the bench entry stays (benches/kernel_tiers.rs) so the
// family is no longer unmeasured. (These six moved into the default build in
// 0.2.9, so the NEON omission rests purely on the Apple Silicon measurement.)
//
// This does NOT apply to elementwise ops (depth conversion),
// which use vmovl/vcvtq/vmulq rather than structure loads — see below.
// ===========================================================================

const BR_SHUF_MASK_NEON: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
const ROTATE_LEFT_SHUF_NEON: [u8; 16] = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12];
const ROTATE_RIGHT_SHUF_NEON: [u8; 16] = [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14];
const REVERSE_4BPP_SHUF_NEON: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];

#[rite]
fn shuffle_4bpp_inplace_row_neon(_token: NeonToken, row: &mut [u8], mask_bytes: &[u8; 16]) {
    let mask = vld1q_u8(mask_bytes);
    let (chunks, rem) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = vld1q_u8(chunk);
        vst1q_u8(chunk, vqtbl1q_u8(v, mask));
    }
    let rem_len = rem.len() & 12;
    for px in rem[..rem_len].as_chunks_mut::<4>().0 {
        let v = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_ne_bytes(*px)));
        *px = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vqtbl1q_u8(v, mask))).to_ne_bytes();
    }
}

#[target_feature(enable = "neon")]
#[inline(never)]
fn shuffle_4bpp_inplace_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
    mask_bytes: &[u8; 16],
) {
    strided_inplace!(
        |tok, r| shuffle_4bpp_inplace_row_neon(tok, r, mask_bytes),
        t,
        buf,
        w,
        h,
        stride,
        4
    );
}

#[rite]
fn shuffle_4bpp_copy_row_neon(
    _token: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    mask_bytes: &[u8; 16],
) {
    let mask = vld1q_u8(mask_bytes);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<16>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = vld1q_u8(s);
        vst1q_u8(d, vqtbl1q_u8(v, mask));
    }
    let rem_len = s_rem.len() & 12;
    for (s, d) in s_rem[..rem_len]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(d_rem[..rem_len].as_chunks_mut::<4>().0.iter_mut())
    {
        let v = vreinterpretq_u8_u32(vdupq_n_u32(u32::from_ne_bytes(*s)));
        *d = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(vqtbl1q_u8(v, mask))).to_ne_bytes();
    }
}

#[target_feature(enable = "neon")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn shuffle_4bpp_copy_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    mask_bytes: &[u8; 16],
) {
    strided_copy!(
        |tok, sr, dr| shuffle_4bpp_copy_row_neon(tok, sr, dr, mask_bytes),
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
fn or_4bpp_inplace_row_neon(_token: NeonToken, row: &mut [u8], alpha: u32) {
    let alpha_v = vreinterpretq_u8_u32(vdupq_n_u32(alpha));
    let (chunks, rem) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = vld1q_u8(chunk);
        vst1q_u8(chunk, vorrq_u8(v, alpha_v));
    }
    let rem_len = rem.len() & 12;
    for px in rem[..rem_len].as_chunks_mut::<4>().0 {
        *px = (u32::from_le_bytes(*px) | alpha).to_le_bytes();
    }
}

#[target_feature(enable = "neon")]
#[inline(never)]
fn or_4bpp_inplace_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
    alpha: u32,
) {
    strided_inplace!(
        |tok, r| or_4bpp_inplace_row_neon(tok, r, alpha),
        t,
        buf,
        w,
        h,
        stride,
        4
    );
}

#[rite]
pub(super) fn swap_br_row_neon(token: NeonToken, row: &mut [u8]) {
    shuffle_4bpp_inplace_row_neon(token, row, &BR_SHUF_MASK_NEON);
}

#[rite]
pub(super) fn copy_swap_br_row_neon(token: NeonToken, src: &[u8], dst: &mut [u8]) {
    shuffle_4bpp_copy_row_neon(token, src, dst, &BR_SHUF_MASK_NEON);
}

#[rite]
pub(super) fn fill_alpha_row_neon(token: NeonToken, row: &mut [u8]) {
    or_4bpp_inplace_row_neon(token, row, 0xFF00_0000);
}

const GRAY_EXPAND_M0_NEON: [u8; 16] = [0, 0, 0, 0x80, 1, 1, 1, 0x80, 2, 2, 2, 0x80, 3, 3, 3, 0x80];
const GRAY_EXPAND_AF_M0_NEON: [u8; 16] =
    [0x80, 0, 0, 0, 0x80, 1, 1, 1, 0x80, 2, 2, 2, 0x80, 3, 3, 3];
const GA_EXPAND_M0_NEON: [u8; 16] = [0, 0, 0, 1, 2, 2, 2, 3, 4, 4, 4, 5, 6, 6, 6, 7];
const GA_EXPAND_AF_M0_NEON: [u8; 16] = [1, 0, 0, 0, 3, 2, 2, 2, 5, 4, 4, 4, 7, 6, 6, 6];

#[rite]
fn gray_to_4bpp_shared_row_neon(
    _token: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    m0_bytes: &[u8; 16],
    alpha_u32: u32,
) {
    let m0 = vld1q_u8(m0_bytes);
    let m1 = vaddq_u8(m0, vdupq_n_u8(4));
    let m2 = vaddq_u8(m0, vdupq_n_u8(8));
    let m3 = vaddq_u8(m0, vdupq_n_u8(12));
    let alpha = vreinterpretq_u8_u32(vdupq_n_u32(alpha_u32));
    let npx = src.len().min(dst.len() / 4);
    let (s_chunks, s_rem) = src[..npx].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 4].as_chunks_mut::<64>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let grays = vld1q_u8(s);
        let [d0, d1, d2, d3] = d.as_chunks_mut::<16>().0 else {
            unreachable!()
        };
        vst1q_u8(d0, vorrq_u8(vqtbl1q_u8(grays, m0), alpha));
        vst1q_u8(d1, vorrq_u8(vqtbl1q_u8(grays, m1), alpha));
        vst1q_u8(d2, vorrq_u8(vqtbl1q_u8(grays, m2), alpha));
        vst1q_u8(d3, vorrq_u8(vqtbl1q_u8(grays, m3), alpha));
    }
    let s_rem = &s_rem[..s_rem.len() & 15];
    for (&v, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
        *d = ((v as u32).wrapping_mul(0x0101_0101) | alpha_u32).to_le_bytes();
    }
}

#[target_feature(enable = "neon")]
#[inline(never)]
fn gray_to_4bpp_shared_neon(
    token: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    m0_bytes: &[u8; 16],
    alpha_u32: u32,
) {
    gray_to_4bpp_shared_row_neon(token, src, dst, m0_bytes, alpha_u32);
}

#[target_feature(enable = "neon")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gray_to_4bpp_shared_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    m0_bytes: &[u8; 16],
    alpha_u32: u32,
) {
    strided_copy!(
        |tok, sr, dr| gray_to_4bpp_shared_row_neon(tok, sr, dr, m0_bytes, alpha_u32),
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
fn gray_alpha_to_4bpp_shared_row_neon(
    _token: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    m0_bytes: &[u8; 16],
) {
    let m0 = vld1q_u8(m0_bytes);
    let m1 = vaddq_u8(m0, vdupq_n_u8(8));
    let npx = (src.len() / 2).min(dst.len() / 4);
    let (s_chunks, s_rem) = src[..npx * 2].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 4].as_chunks_mut::<32>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let gas = vld1q_u8(s);
        let [d0, d1] = d.as_chunks_mut::<16>().0 else {
            unreachable!()
        };
        vst1q_u8(d0, vqtbl1q_u8(gas, m0));
        vst1q_u8(d1, vqtbl1q_u8(gas, m1));
    }
    let s_rem = &s_rem[..s_rem.len() & 14];
    for (ga, d) in s_rem
        .as_chunks::<2>()
        .0
        .iter()
        .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        let ga16 = ga[0] as u32 | ((ga[1] as u32) << 8);
        let out = vqtbl1q_u8(vreinterpretq_u8_u32(vdupq_n_u32(ga16)), m0);
        *d = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(out)).to_le_bytes();
    }
}

#[target_feature(enable = "neon")]
#[inline(never)]
fn gray_alpha_to_4bpp_shared_neon(
    token: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    m0_bytes: &[u8; 16],
) {
    gray_alpha_to_4bpp_shared_row_neon(token, src, dst, m0_bytes);
}

#[target_feature(enable = "neon")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn gray_alpha_to_4bpp_shared_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
    m0_bytes: &[u8; 16],
) {
    strided_copy!(
        |tok, sr, dr| gray_alpha_to_4bpp_shared_row_neon(tok, sr, dr, m0_bytes),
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

// 3bpp swap in-place: vld3q deinterleaves channels, swap, vst3q reinterleaves.
// This is 2.3x faster than scalar because LLVM can't autovectorize an inplace
// 3-byte element swap (overlapping reads/writes with non-power-of-2 stride).
#[rite]
pub(super) fn swap_bgr_row_neon(_token: NeonToken, row: &mut [u8]) {
    let (chunks, rem) = row.as_chunks_mut::<48>();
    for chunk in chunks {
        let uint8x16x3_t(c0, c1, c2) = vld3q_u8(chunk);
        vst3q_u8(chunk, uint8x16x3_t(c2, c1, c0));
    }
    for px in rem.as_chunks_mut::<3>().0 {
        px.swap(0, 2);
    }
}

// ===========================================================================
// ARM NEON — ARGB/XRGB rite row implementations
// ===========================================================================

#[rite]
pub(super) fn rotate_left_row_neon(token: NeonToken, row: &mut [u8]) {
    shuffle_4bpp_inplace_row_neon(token, row, &ROTATE_LEFT_SHUF_NEON);
}

#[rite]
pub(super) fn copy_rotate_left_row_neon(token: NeonToken, src: &[u8], dst: &mut [u8]) {
    shuffle_4bpp_copy_row_neon(token, src, dst, &ROTATE_LEFT_SHUF_NEON);
}

#[rite]
pub(super) fn rotate_right_row_neon(token: NeonToken, row: &mut [u8]) {
    shuffle_4bpp_inplace_row_neon(token, row, &ROTATE_RIGHT_SHUF_NEON);
}

#[rite]
pub(super) fn copy_rotate_right_row_neon(token: NeonToken, src: &[u8], dst: &mut [u8]) {
    shuffle_4bpp_copy_row_neon(token, src, dst, &ROTATE_RIGHT_SHUF_NEON);
}

#[rite]
pub(super) fn reverse_4bpp_row_neon(token: NeonToken, row: &mut [u8]) {
    shuffle_4bpp_inplace_row_neon(token, row, &REVERSE_4BPP_SHUF_NEON);
}

#[rite]
pub(super) fn copy_reverse_4bpp_row_neon(token: NeonToken, src: &[u8], dst: &mut [u8]) {
    shuffle_4bpp_copy_row_neon(token, src, dst, &REVERSE_4BPP_SHUF_NEON);
}

#[rite]
pub(super) fn fill_alpha_first_row_neon(token: NeonToken, row: &mut [u8]) {
    or_4bpp_inplace_row_neon(token, row, 0x0000_00FF);
}

// ===========================================================================
// ARM arcane contiguous wrappers
// ===========================================================================

#[arcane]
pub(super) fn swap_br_impl_neon(t: NeonToken, b: &mut [u8]) {
    swap_br_row_neon(t, b);
}
#[arcane]
pub(super) fn copy_swap_br_impl_neon(t: NeonToken, s: &[u8], d: &mut [u8]) {
    copy_swap_br_row_neon(t, s, d);
}
#[arcane]
pub(super) fn fill_alpha_impl_neon(t: NeonToken, b: &mut [u8]) {
    fill_alpha_row_neon(t, b);
}
#[arcane]
pub(super) fn gray_to_4bpp_impl_neon(t: NeonToken, s: &[u8], d: &mut [u8]) {
    gray_to_4bpp_shared_neon(t, s, d, &GRAY_EXPAND_M0_NEON, 0xFF00_0000);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_impl_neon(t: NeonToken, s: &[u8], d: &mut [u8]) {
    gray_alpha_to_4bpp_shared_neon(t, s, d, &GA_EXPAND_M0_NEON);
}
#[arcane]
pub(super) fn swap_bgr_impl_neon(t: NeonToken, b: &mut [u8]) {
    swap_bgr_row_neon(t, b);
}
#[arcane]
pub(super) fn rotate_left_impl_neon(t: NeonToken, b: &mut [u8]) {
    rotate_left_row_neon(t, b);
}
#[arcane]
pub(super) fn copy_rotate_left_impl_neon(t: NeonToken, s: &[u8], d: &mut [u8]) {
    copy_rotate_left_row_neon(t, s, d);
}
#[arcane]
pub(super) fn rotate_right_impl_neon(t: NeonToken, b: &mut [u8]) {
    rotate_right_row_neon(t, b);
}
#[arcane]
pub(super) fn copy_rotate_right_impl_neon(t: NeonToken, s: &[u8], d: &mut [u8]) {
    copy_rotate_right_row_neon(t, s, d);
}
#[arcane]
pub(super) fn reverse_4bpp_impl_neon(t: NeonToken, b: &mut [u8]) {
    reverse_4bpp_row_neon(t, b);
}
#[arcane]
pub(super) fn copy_reverse_4bpp_impl_neon(t: NeonToken, s: &[u8], d: &mut [u8]) {
    copy_reverse_4bpp_row_neon(t, s, d);
}
#[arcane]
pub(super) fn fill_alpha_first_impl_neon(t: NeonToken, b: &mut [u8]) {
    fill_alpha_first_row_neon(t, b);
}
#[arcane]
pub(super) fn gray_to_4bpp_alpha_first_impl_neon(t: NeonToken, s: &[u8], d: &mut [u8]) {
    gray_to_4bpp_shared_neon(t, s, d, &GRAY_EXPAND_AF_M0_NEON, 0x0000_00FF);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_alpha_first_impl_neon(t: NeonToken, s: &[u8], d: &mut [u8]) {
    gray_alpha_to_4bpp_shared_neon(t, s, d, &GA_EXPAND_AF_M0_NEON);
}

// ===========================================================================
// ARM arcane strided wrappers
// ===========================================================================

#[arcane]
pub(super) fn swap_br_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    shuffle_4bpp_inplace_strided_neon(t, buf, w, h, stride, &BR_SHUF_MASK_NEON);
}
#[arcane]
pub(super) fn copy_swap_br_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    shuffle_4bpp_copy_strided_neon(t, src, dst, w, h, ss, ds, &BR_SHUF_MASK_NEON);
}
#[arcane]
pub(super) fn fill_alpha_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    or_4bpp_inplace_strided_neon(t, buf, w, h, stride, 0xFF00_0000);
}
#[arcane]
pub(super) fn gray_to_4bpp_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    gray_to_4bpp_shared_strided_neon(t, src, dst, w, h, ss, ds, &GRAY_EXPAND_M0_NEON, 0xFF00_0000);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    gray_alpha_to_4bpp_shared_strided_neon(t, src, dst, w, h, ss, ds, &GA_EXPAND_M0_NEON);
}
#[arcane]
pub(super) fn swap_bgr_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(swap_bgr_row_neon, t, buf, w, h, stride, 3);
}
#[arcane]
pub(super) fn rotate_left_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    shuffle_4bpp_inplace_strided_neon(t, buf, w, h, stride, &ROTATE_LEFT_SHUF_NEON);
}
#[arcane]
pub(super) fn copy_rotate_left_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    shuffle_4bpp_copy_strided_neon(t, src, dst, w, h, ss, ds, &ROTATE_LEFT_SHUF_NEON);
}
#[arcane]
pub(super) fn rotate_right_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    shuffle_4bpp_inplace_strided_neon(t, buf, w, h, stride, &ROTATE_RIGHT_SHUF_NEON);
}
#[arcane]
pub(super) fn copy_rotate_right_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    shuffle_4bpp_copy_strided_neon(t, src, dst, w, h, ss, ds, &ROTATE_RIGHT_SHUF_NEON);
}
#[arcane]
pub(super) fn reverse_4bpp_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    shuffle_4bpp_inplace_strided_neon(t, buf, w, h, stride, &REVERSE_4BPP_SHUF_NEON);
}
#[arcane]
pub(super) fn copy_reverse_4bpp_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    shuffle_4bpp_copy_strided_neon(t, src, dst, w, h, ss, ds, &REVERSE_4BPP_SHUF_NEON);
}
#[arcane]
pub(super) fn fill_alpha_first_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    or_4bpp_inplace_strided_neon(t, buf, w, h, stride, 0x0000_00FF);
}
#[arcane]
pub(super) fn gray_to_4bpp_alpha_first_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    gray_to_4bpp_shared_strided_neon(
        t,
        src,
        dst,
        w,
        h,
        ss,
        ds,
        &GRAY_EXPAND_AF_M0_NEON,
        0x0000_00FF,
    );
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_alpha_first_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    gray_alpha_to_4bpp_shared_strided_neon(t, src, dst, w, h, ss, ds, &GA_EXPAND_AF_M0_NEON);
}

// ===========================================================================
// Integer depth conversion
// ===========================================================================

mod sample_ops {
    use archmage::prelude::*;

    // -----------------------------------------------------------------------
    // Depth conversions
    // -----------------------------------------------------------------------

    /// u8 → u16 via byte duplication (`v * 257 == (v << 8) | v`). 16 elements/iter.
    #[rite]
    pub(in crate::bytes) fn convert_u8_to_u16_row_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 2);
        let (s_chunks, s_rem) = src[..n].as_chunks::<16>();
        let (d_chunks, d_rem) = dst[..n * 2].as_chunks_mut::<32>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let v = vld1q_u8(s);
            let [d0, d1] = d.as_chunks_mut::<16>().0 else {
                unreachable!()
            };
            vst1q_u8(d0, vzip1q_u8(v, v));
            vst1q_u8(d1, vzip2q_u8(v, v));
        }
        let s_rem = &s_rem[..s_rem.len() & 15];
        for (&s, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<2>().0.iter_mut()) {
            *d = [s, s];
        }
    }

    /// u16 → u8 rounded to nearest: `t = v.saturating_add(128); (t - (t >> 8)) >> 8`
    /// (exact for all 65,536 u16 values). 16 elements/iter.
    #[rite]
    pub(in crate::bytes) fn convert_u16_to_u8_row_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) {
        let c128 = vdupq_n_u16(128);
        let n = (src.len() / 2).min(dst.len());
        let (s_chunks, s_rem) = src[..n * 2].as_chunks::<32>();
        let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<16>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let [s0, s1] = s.as_chunks::<16>().0 else {
                unreachable!()
            };
            let t0 = vqaddq_u16(vreinterpretq_u16_u8(vld1q_u8(s0)), c128);
            let t1 = vqaddq_u16(vreinterpretq_u16_u8(vld1q_u8(s1)), c128);
            let r0 = vshrq_n_u16::<8>(vsubq_u16(t0, vshrq_n_u16::<8>(t0)));
            let r1 = vshrq_n_u16::<8>(vsubq_u16(t1, vshrq_n_u16::<8>(t1)));
            vst1q_u8(d, vcombine_u8(vmovn_u16(r0), vmovn_u16(r1)));
        }
        let s_rem = &s_rem[..s_rem.len() & 30];
        for (s, d) in s_rem.as_chunks::<2>().0.iter().zip(d_rem.iter_mut()) {
            let v = u16::from_ne_bytes(*s);
            *d = ((v as u32 + 128) / 257) as u8;
        }
    }

    // -----------------------------------------------------------------------
    // Contiguous arcane wrappers
    // -----------------------------------------------------------------------

    macro_rules! neon_copy_impl {
        ($name:ident, $row:ident) => {
            #[arcane]
            pub(in crate::bytes) fn $name(t: NeonToken, s: &[u8], d: &mut [u8]) {
                $row(t, s, d);
            }
        };
    }

    neon_copy_impl!(convert_u8_to_u16_impl_neon, convert_u8_to_u16_row_neon);
    neon_copy_impl!(convert_u16_to_u8_impl_neon, convert_u16_to_u8_row_neon);

    // -----------------------------------------------------------------------
    // Strided arcane wrappers
    // -----------------------------------------------------------------------

    /// Strided copy wrapper. `$sb`/`$db` are source/dest bytes per element.
    macro_rules! neon_copy_strided {
        ($name:ident, $row:ident, $sb:expr, $db:expr) => {
            #[arcane]
            pub(in crate::bytes) fn $name(
                t: NeonToken,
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

    neon_copy_strided!(
        convert_u8_to_u16_strided_neon,
        convert_u8_to_u16_row_neon,
        1,
        2
    );
    neon_copy_strided!(
        convert_u16_to_u8_strided_neon,
        convert_u16_to_u8_row_neon,
        2,
        1
    );
}

pub(super) use sample_ops::*;
