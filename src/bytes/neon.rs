use archmage::prelude::*;

use super::swap_br_pixel;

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
// EXTENDED 2026-08-01 to the gray family. The six gray ops (gray_to_rgb,
// gray_alpha_to_rgb, gray_to_gray_alpha, gray_alpha_to_gray,
// rgb_to_gray_identity, rgba_to_gray_identity) dispatch [scalar] only and were
// in no benchmark, so they looked like the same "no arm exists" gap that turned
// out to be real in zenblend. They are not. `rgb_to_gray_identity` is the
// strongest candidate in the family — a PURE deinterleave (take every 3rd byte)
// where vld3q_u8 does the whole job in hardware and 2/3 of the loaded data is
// discarded, so the write side is a third of the read side. That is a genuinely
// different shape from the 3->4 / 4->3 / 3bpp ops measured above, which is why
// it was worth testing rather than assuming.
//
// Measured anyway: neon 89.0us vs scalar 87.9us on 1 MP = 0.99x. No gain. The
// rule above therefore covers reductions and pure-deinterleave shapes too, not
// only the same-or-growing-width copies it was originally derived from. The
// kernel was reverted; the bench entry stays (benches/kernel_tiers.rs) so the
// family is no longer unmeasured.
//
// Note these six are behind `feature = "experimental"` and are not in a default
// build, which is a second reason not to carry a kernel for them.
//
// This does NOT apply to elementwise ops (depth conversion, premul/unpremul),
// which use vmovl/vcvtq/vmulq rather than structure loads — see below.
// ===========================================================================

#[rite]
pub(super) fn swap_br_row_neon(_token: NeonToken, row: &mut [u8]) {
    let mask_bytes: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
    let mask = vld1q_u8(&mask_bytes);
    let (chunks, rem) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = vld1q_u8(chunk);
        vst1q_u8(chunk, vqtbl1q_u8(v, mask));
    }
    let rem_px = rem.as_chunks_mut::<4>().0;
    for px in rem_px {
        *px = swap_br_pixel(*px);
    }
}

#[rite]
pub(super) fn copy_swap_br_row_neon(_token: NeonToken, src: &[u8], dst: &mut [u8]) {
    let mask_bytes: [u8; 16] = [2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15];
    let mask = vld1q_u8(&mask_bytes);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<16>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = vld1q_u8(s);
        vst1q_u8(d, vqtbl1q_u8(v, mask));
    }
    for (s, d) in s_rem
        .as_chunks::<4>()
        .0
        .iter()
        .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        *d = swap_br_pixel(*s);
    }
}

#[rite]
pub(super) fn fill_alpha_row_neon(_token: NeonToken, row: &mut [u8]) {
    let ab: [u8; 16] = [0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF];
    let alpha = vld1q_u8(&ab);
    let (chunks, rem) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = vld1q_u8(chunk);
        vst1q_u8(chunk, vorrq_u8(v, alpha));
    }
    for px in rem.as_chunks_mut::<4>().0 {
        let v = u32::from_le_bytes(*px);
        *px = (v | 0xFF00_0000).to_le_bytes();
    }
}

#[rite]
pub(super) fn gray_to_4bpp_row_neon(_token: NeonToken, src: &[u8], dst: &mut [u8]) {
    let masks: [[u8; 16]; 4] = [
        [0, 0, 0, 0x80, 1, 1, 1, 0x80, 2, 2, 2, 0x80, 3, 3, 3, 0x80],
        [4, 4, 4, 0x80, 5, 5, 5, 0x80, 6, 6, 6, 0x80, 7, 7, 7, 0x80],
        [
            8, 8, 8, 0x80, 9, 9, 9, 0x80, 10, 10, 10, 0x80, 11, 11, 11, 0x80,
        ],
        [
            12, 12, 12, 0x80, 13, 13, 13, 0x80, 14, 14, 14, 0x80, 15, 15, 15, 0x80,
        ],
    ];
    let m: [_; 4] = core::array::from_fn(|i| vld1q_u8(&masks[i]));
    let ab: [u8; 16] = [0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF];
    let alpha = vld1q_u8(&ab);
    let npx = src.len().min(dst.len() / 4);
    let (s_chunks, s_rem) = src[..npx].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 4].as_chunks_mut::<64>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let grays = vld1q_u8(s);
        let d4 = d.as_chunks_mut::<16>().0;
        for (j, out) in d4.iter_mut().enumerate() {
            vst1q_u8(out, vorrq_u8(vqtbl1q_u8(grays, m[j]), alpha));
        }
    }
    for (&v, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
        let g = v as u32;
        *d = (g | (g << 8) | (g << 16) | 0xFF00_0000).to_le_bytes();
    }
}

#[rite]
pub(super) fn gray_alpha_to_4bpp_row_neon(_token: NeonToken, src: &[u8], dst: &mut [u8]) {
    let masks: [[u8; 16]; 2] = [
        [0, 0, 0, 1, 2, 2, 2, 3, 4, 4, 4, 5, 6, 6, 6, 7],
        [8, 8, 8, 9, 10, 10, 10, 11, 12, 12, 12, 13, 14, 14, 14, 15],
    ];
    let m0 = vld1q_u8(&masks[0]);
    let m1 = vld1q_u8(&masks[1]);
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
    for (ga, d) in s_rem
        .as_chunks::<2>()
        .0
        .iter()
        .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        let g = ga[0] as u32;
        *d = (g | (g << 8) | (g << 16) | ((ga[1] as u32) << 24)).to_le_bytes();
    }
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
pub(super) fn rotate_left_row_neon(_token: NeonToken, row: &mut [u8]) {
    let mask_bytes: [u8; 16] = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12];
    let mask = vld1q_u8(&mask_bytes);
    let (chunks, rem) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = vld1q_u8(chunk);
        vst1q_u8(chunk, vqtbl1q_u8(v, mask));
    }
    for px in rem.as_chunks_mut::<4>().0 {
        *px = [px[1], px[2], px[3], px[0]];
    }
}

#[rite]
pub(super) fn copy_rotate_left_row_neon(_token: NeonToken, src: &[u8], dst: &mut [u8]) {
    let mask_bytes: [u8; 16] = [1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8, 13, 14, 15, 12];
    let mask = vld1q_u8(&mask_bytes);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<16>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = vld1q_u8(s);
        vst1q_u8(d, vqtbl1q_u8(v, mask));
    }
    for (s, d) in s_rem
        .as_chunks::<4>()
        .0
        .iter()
        .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        *d = [s[1], s[2], s[3], s[0]];
    }
}

#[rite]
pub(super) fn rotate_right_row_neon(_token: NeonToken, row: &mut [u8]) {
    let mask_bytes: [u8; 16] = [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14];
    let mask = vld1q_u8(&mask_bytes);
    let (chunks, rem) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = vld1q_u8(chunk);
        vst1q_u8(chunk, vqtbl1q_u8(v, mask));
    }
    for px in rem.as_chunks_mut::<4>().0 {
        *px = [px[3], px[0], px[1], px[2]];
    }
}

#[rite]
pub(super) fn copy_rotate_right_row_neon(_token: NeonToken, src: &[u8], dst: &mut [u8]) {
    let mask_bytes: [u8; 16] = [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10, 15, 12, 13, 14];
    let mask = vld1q_u8(&mask_bytes);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<16>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = vld1q_u8(s);
        vst1q_u8(d, vqtbl1q_u8(v, mask));
    }
    for (s, d) in s_rem
        .as_chunks::<4>()
        .0
        .iter()
        .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        *d = [s[3], s[0], s[1], s[2]];
    }
}

#[rite]
pub(super) fn reverse_4bpp_row_neon(_token: NeonToken, row: &mut [u8]) {
    let mask_bytes: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];
    let mask = vld1q_u8(&mask_bytes);
    let (chunks, rem) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = vld1q_u8(chunk);
        vst1q_u8(chunk, vqtbl1q_u8(v, mask));
    }
    for px in rem.as_chunks_mut::<4>().0 {
        *px = u32::from_ne_bytes(*px).swap_bytes().to_ne_bytes();
    }
}

#[rite]
pub(super) fn copy_reverse_4bpp_row_neon(_token: NeonToken, src: &[u8], dst: &mut [u8]) {
    let mask_bytes: [u8; 16] = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];
    let mask = vld1q_u8(&mask_bytes);
    let n = src.len().min(dst.len());
    let (s_chunks, s_rem) = src[..n].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<16>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let v = vld1q_u8(s);
        vst1q_u8(d, vqtbl1q_u8(v, mask));
    }
    for (s, d) in s_rem
        .as_chunks::<4>()
        .0
        .iter()
        .zip(d_rem.as_chunks_mut::<4>().0.iter_mut())
    {
        *d = u32::from_ne_bytes(*s).swap_bytes().to_ne_bytes();
    }
}

#[rite]
pub(super) fn fill_alpha_first_row_neon(_token: NeonToken, row: &mut [u8]) {
    let ab: [u8; 16] = [0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0];
    let alpha = vld1q_u8(&ab);
    let (chunks, rem) = row.as_chunks_mut::<16>();
    for chunk in chunks {
        let v = vld1q_u8(chunk);
        vst1q_u8(chunk, vorrq_u8(v, alpha));
    }
    for px in rem.as_chunks_mut::<4>().0 {
        px[0] = 0xFF;
    }
}

#[rite]
pub(super) fn gray_to_4bpp_alpha_first_row_neon(_token: NeonToken, src: &[u8], dst: &mut [u8]) {
    let masks: [[u8; 16]; 4] = [
        [0x80, 0, 0, 0, 0x80, 1, 1, 1, 0x80, 2, 2, 2, 0x80, 3, 3, 3],
        [0x80, 4, 4, 4, 0x80, 5, 5, 5, 0x80, 6, 6, 6, 0x80, 7, 7, 7],
        [
            0x80, 8, 8, 8, 0x80, 9, 9, 9, 0x80, 10, 10, 10, 0x80, 11, 11, 11,
        ],
        [
            0x80, 12, 12, 12, 0x80, 13, 13, 13, 0x80, 14, 14, 14, 0x80, 15, 15, 15,
        ],
    ];
    let m: [_; 4] = core::array::from_fn(|i| vld1q_u8(&masks[i]));
    let ab: [u8; 16] = [0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0];
    let alpha = vld1q_u8(&ab);
    let npx = src.len().min(dst.len() / 4);
    let (s_chunks, s_rem) = src[..npx].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..npx * 4].as_chunks_mut::<64>();
    for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
        let grays = vld1q_u8(s);
        let d4 = d.as_chunks_mut::<16>().0;
        for (j, out) in d4.iter_mut().enumerate() {
            vst1q_u8(out, vorrq_u8(vqtbl1q_u8(grays, m[j]), alpha));
        }
    }
    for (&v, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
        *d = [0xFF, v, v, v];
    }
}

#[rite]
pub(super) fn gray_alpha_to_4bpp_alpha_first_row_neon(
    _token: NeonToken,
    src: &[u8],
    dst: &mut [u8],
) {
    let masks: [[u8; 16]; 2] = [
        [1, 0, 0, 0, 3, 2, 2, 2, 5, 4, 4, 4, 7, 6, 6, 6],
        [9, 8, 8, 8, 11, 10, 10, 10, 13, 12, 12, 12, 15, 14, 14, 14],
    ];
    let m0 = vld1q_u8(&masks[0]);
    let m1 = vld1q_u8(&masks[1]);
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
    gray_to_4bpp_row_neon(t, s, d);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_impl_neon(t: NeonToken, s: &[u8], d: &mut [u8]) {
    gray_alpha_to_4bpp_row_neon(t, s, d);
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
    gray_to_4bpp_alpha_first_row_neon(t, s, d);
}
#[arcane]
pub(super) fn gray_alpha_to_4bpp_alpha_first_impl_neon(t: NeonToken, s: &[u8], d: &mut [u8]) {
    gray_alpha_to_4bpp_alpha_first_row_neon(t, s, d);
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
    strided_inplace!(swap_br_row_neon, t, buf, w, h, stride, 4);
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
    strided_copy!(copy_swap_br_row_neon, t, src, dst, w, h, ss, ds, 4, 4);
}
#[arcane]
pub(super) fn fill_alpha_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(fill_alpha_row_neon, t, buf, w, h, stride, 4);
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
    strided_copy!(gray_to_4bpp_row_neon, t, src, dst, w, h, ss, ds, 1, 4);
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
    strided_copy!(gray_alpha_to_4bpp_row_neon, t, src, dst, w, h, ss, ds, 2, 4);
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
    strided_inplace!(rotate_left_row_neon, t, buf, w, h, stride, 4);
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
    strided_copy!(copy_rotate_left_row_neon, t, src, dst, w, h, ss, ds, 4, 4);
}
#[arcane]
pub(super) fn rotate_right_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(rotate_right_row_neon, t, buf, w, h, stride, 4);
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
    strided_copy!(copy_rotate_right_row_neon, t, src, dst, w, h, ss, ds, 4, 4);
}
#[arcane]
pub(super) fn reverse_4bpp_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(reverse_4bpp_row_neon, t, buf, w, h, stride, 4);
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
    strided_copy!(copy_reverse_4bpp_row_neon, t, src, dst, w, h, ss, ds, 4, 4);
}
#[arcane]
pub(super) fn fill_alpha_first_strided_neon(
    t: NeonToken,
    buf: &mut [u8],
    w: usize,
    h: usize,
    stride: usize,
) {
    strided_inplace!(fill_alpha_first_row_neon, t, buf, w, h, stride, 4);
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
    strided_copy!(
        gray_to_4bpp_alpha_first_row_neon,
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
pub(super) fn gray_alpha_to_4bpp_alpha_first_strided_neon(
    t: NeonToken,
    src: &[u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    ss: usize,
    ds: usize,
) {
    strided_copy!(
        gray_alpha_to_4bpp_alpha_first_row_neon,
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
// Experimental: depth conversion + premultiply (feature = "experimental")
//
// These are elementwise (vmovl / vcvtq / vmulq / vdivq), not structure loads,
// so the cross-bpp finding documented at the top of this file does not apply.
// Every kernel below is bit-exact with its scalar counterpart: true IEEE
// division (vdivq_f32) rather than a reciprocal approximation, and
// truncating vcvtq_u32_f32 to match Rust's saturating `as` cast.
// ===========================================================================

mod sample_ops {
    use archmage::prelude::*;

    /// Reinterpret 16 bytes as 4 × f32 lanes.
    #[cfg(feature = "experimental")]
    #[rite]
    fn load_f32x4(_t: NeonToken, chunk: &[u8; 16]) -> float32x4_t {
        vreinterpretq_f32_u8(vld1q_u8(chunk))
    }

    /// Store 4 × f32 lanes as 16 bytes.
    #[cfg(feature = "experimental")]
    #[rite]
    fn store_f32x4(_t: NeonToken, chunk: &mut [u8; 16], v: float32x4_t) {
        vst1q_u8(chunk, vreinterpretq_u8_f32(v));
    }

    // -----------------------------------------------------------------------
    // Depth conversions
    // -----------------------------------------------------------------------

    /// u8 → u16 via `v * 257`. 16 elements/iter.
    #[rite]
    pub(in crate::bytes) fn convert_u8_to_u16_row_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) {
        let n = src.len().min(dst.len() / 2);
        let (s_chunks, s_rem) = src[..n].as_chunks::<16>();
        let (d_chunks, d_rem) = dst[..n * 2].as_chunks_mut::<32>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let v = vld1q_u8(s);
            let lo = vmulq_n_u16(vmovl_u8(vget_low_u8(v)), 257);
            let hi = vmulq_n_u16(vmovl_high_u8(v), 257);
            let [d0, d1] = d.as_chunks_mut::<16>().0 else {
                unreachable!()
            };
            vst1q_u8(d0, vreinterpretq_u8_u16(lo));
            vst1q_u8(d1, vreinterpretq_u8_u16(hi));
        }
        for (&s, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<2>().0.iter_mut()) {
            *d = ((s as u16) * 257).to_ne_bytes();
        }
    }

    /// u16 → u8 rounded to nearest, equivalent to `(v + 128) / 257`. 8 elements/iter.
    #[rite]
    pub(in crate::bytes) fn convert_u16_to_u8_row_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) {
        let n = (src.len() / 2).min(dst.len());
        let (s_chunks, s_rem) = src[..n * 2].as_chunks::<16>();
        let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<8>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let v = vreinterpretq_u16_u8(vld1q_u8(s));
            let lo = vshrq_n_u32::<16>(vmulq_n_u32(
                vaddq_u32(vmovl_u16(vget_low_u16(v)), vdupq_n_u32(129)),
                255,
            ));
            let hi = vshrq_n_u32::<16>(vmulq_n_u32(
                vaddq_u32(vmovl_high_u16(v), vdupq_n_u32(129)),
                255,
            ));
            let packed16 = vcombine_u16(vmovn_u32(lo), vmovn_u32(hi));
            let packed8 = vmovn_u16(packed16);
            vst1_u8(d, packed8);
        }
        for (s, d) in s_rem.as_chunks::<2>().0.iter().zip(d_rem.iter_mut()) {
            let v = u16::from_ne_bytes(*s);
            *d = ((v as u32 + 128) / 257) as u8;
        }
    }

    /// Normalize u8 using a rounded f32 reciprocal. 16 elements/iter.
    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn convert_u8_to_f32_row_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) {
        let scale = vdupq_n_f32(1.0 / 255.0);
        let n = src.len().min(dst.len() / 4);
        let (s_chunks, s_rem) = src[..n].as_chunks::<16>();
        let (d_chunks, d_rem) = dst[..n * 4].as_chunks_mut::<64>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let v = vld1q_u8(s);
            let w16lo = vmovl_u8(vget_low_u8(v));
            let w16hi = vmovl_high_u8(v);
            // Straight-line: binding these in an array forces a stack spill of
            // every vector, which measured 52% slower than the scalar path.
            let f0 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(w16lo))), scale);
            let f1 = vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(w16lo)), scale);
            let f2 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(w16hi))), scale);
            let f3 = vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(w16hi)), scale);
            let [d0, d1, d2, d3] = d.as_chunks_mut::<16>().0 else {
                unreachable!()
            };
            store_f32x4(_t, d0, f0);
            store_f32x4(_t, d1, f1);
            store_f32x4(_t, d2, f2);
            store_f32x4(_t, d3, f3);
        }
        for (&s, d) in s_rem.iter().zip(d_rem.as_chunks_mut::<4>().0.iter_mut()) {
            *d = (s as f32 * (1.0 / 255.0)).to_ne_bytes();
        }
    }

    /// Normalize u16 using a rounded f32 reciprocal. 8 elements/iter.
    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn convert_u16_to_f32_row_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) {
        let scale = vdupq_n_f32(1.0 / 65535.0);
        let n = (src.len() / 2).min(dst.len() / 4);
        let (s_chunks, s_rem) = src[..n * 2].as_chunks::<16>();
        let (d_chunks, d_rem) = dst[..n * 4].as_chunks_mut::<32>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let v = vreinterpretq_u16_u8(vld1q_u8(s));
            let f0 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(v))), scale);
            let f1 = vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(v)), scale);
            let [d0, d1] = d.as_chunks_mut::<16>().0 else {
                unreachable!()
            };
            store_f32x4(_t, d0, f0);
            store_f32x4(_t, d1, f1);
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
    pub(in crate::bytes) fn convert_f32_to_u8_row_neon(t: NeonToken, src: &[u8], dst: &mut [u8]) {
        use magetypes::simd::generic::f32x4 as V;
        const CFG: u32 = magetypes::numerics::IntConvert::new().saturate_all().bits();
        let n = (src.len() / 4).min(dst.len());
        let (blocks, tail) = src[..n * 4].as_chunks::<16>();
        let (d_blocks, d_tail) = dst[..n].as_chunks_mut::<4>();
        let zero = V::zero_t(t);
        let one = V::splat_t(t, 1.0);
        let scale = V::splat_t(t, 255.0);
        for (src, dst) in blocks.iter().zip(d_blocks) {
            let v = load_f32x4(t, src);
            let clamped = V::from_raw_t(t, vminq_f32(vmaxq_f32(v, zero.raw()), one.raw()));
            let converted = (clamped * scale).to_u8_with::<CFG>();
            dst.copy_from_slice(bytemuck::bytes_of(&converted));
        }
        super::super::scalar::convert_f32_to_u8_row_scalar(archmage::ScalarToken, tail, d_tail);
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn convert_f32_to_u16_row_neon(t: NeonToken, src: &[u8], dst: &mut [u8]) {
        use magetypes::simd::generic::f32x4 as V;
        const CFG: u32 = magetypes::numerics::IntConvert::new().saturate_all().bits();
        let n = (src.len() / 4).min(dst.len() / 2);
        let (blocks, tail) = src[..n * 4].as_chunks::<16>();
        let (d_blocks, d_tail) = dst[..n * 2].as_chunks_mut::<8>();
        let zero = V::zero_t(t);
        let one = V::splat_t(t, 1.0);
        let scale = V::splat_t(t, 65535.0);
        for (src, dst) in blocks.iter().zip(d_blocks) {
            let v = load_f32x4(t, src);
            let clamped = V::from_raw_t(t, vminq_f32(vmaxq_f32(v, zero.raw()), one.raw()));
            let converted = (clamped * scale).to_u16_with::<CFG>();
            dst.copy_from_slice(bytemuck::bytes_of(&converted));
        }
        super::super::scalar::convert_f32_to_u16_row_scalar(archmage::ScalarToken, tail, d_tail);
    }

    // -----------------------------------------------------------------------
    // Premultiply / unpremultiply (f32 RGBA, 16 bytes per pixel)
    // -----------------------------------------------------------------------

    /// Lane mask selecting only the alpha lane (lane 3).
    #[cfg(feature = "experimental")]
    #[rite]
    fn alpha_lane_mask(_t: NeonToken) -> uint32x4_t {
        let m: [u32; 4] = [0, 0, 0, u32::MAX];
        vld1q_u32(&m)
    }

    /// `C' = C * A`, alpha preserved.
    #[cfg(feature = "experimental")]
    #[rite]
    fn premul_px(_t: NeonToken, v: float32x4_t, keep_a: uint32x4_t) -> float32x4_t {
        vbslq_f32(keep_a, v, vmulq_laneq_f32::<3>(v, v))
    }

    /// Reciprocal followed by multiplication, with all four lanes zeroed when A == 0.
    ///
    /// Branchless: the scalar path's `if a == 0.0` becomes a vceqzq_f32 mask
    /// plus a select, which is what makes this worth vectorizing at all.
    #[cfg(feature = "experimental")]
    #[rite]
    fn unpremul_px(_t: NeonToken, v: float32x4_t, keep_a: uint32x4_t) -> float32x4_t {
        let a = vdupq_laneq_f32::<3>(v);
        let zero_mask = vceqzq_f32(a);
        let one = vdupq_n_f32(1.0);
        let scaled = vmulq_f32(v, vdivq_f32(one, a));
        vbslq_f32(zero_mask, vdupq_n_f32(0.0), vbslq_f32(keep_a, v, scaled))
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn premul_f32_row_neon(_t: NeonToken, buf: &mut [u8]) {
        let keep_a = alpha_lane_mask(_t);
        for px in buf.as_chunks_mut::<16>().0 {
            store_f32x4(_t, px, premul_px(_t, load_f32x4(_t, px), keep_a));
        }
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn premul_f32_copy_row_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) {
        let keep_a = alpha_lane_mask(_t);
        for (s, d) in src
            .as_chunks::<16>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<16>().0)
        {
            store_f32x4(_t, d, premul_px(_t, load_f32x4(_t, s), keep_a));
        }
    }

    /// Transpose 4 interleaved RGBA pixels into (r, g, b, a) planes.
    ///
    /// Avoids vld4q_f32 (which needs an f32-aligned `&[f32; 16]`; our buffers
    /// are `&[u8]`) and lets one vdivq_f32 serve four pixels instead of one.
    #[cfg(feature = "experimental")]
    #[rite]
    fn transpose4(
        _t: NeonToken,
        p0: float32x4_t,
        p1: float32x4_t,
        p2: float32x4_t,
        p3: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        let t0 = vtrn1q_f32(p0, p1);
        let t1 = vtrn2q_f32(p0, p1);
        let t2 = vtrn1q_f32(p2, p3);
        let t3 = vtrn2q_f32(p2, p3);
        (
            vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)),
            vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)),
            vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)),
            vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)),
        )
    }

    /// Unpremultiply 4 pixels held as planes. One divide serves all four.
    #[cfg(feature = "experimental")]
    #[rite]
    fn unpremul_planes(
        _t: NeonToken,
        r: float32x4_t,
        g: float32x4_t,
        b: float32x4_t,
        a: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        // Bit-exact with the scalar path: reciprocal first, then multiply.
        let zero_a = vceqzq_f32(a);
        let one = vdupq_n_f32(1.0);
        let inv = vdivq_f32(one, a);
        let zero = vdupq_n_f32(0.0);
        (
            vbslq_f32(zero_a, zero, vmulq_f32(r, inv)),
            vbslq_f32(zero_a, zero, vmulq_f32(g, inv)),
            vbslq_f32(zero_a, zero, vmulq_f32(b, inv)),
            vbslq_f32(zero_a, zero, a),
        )
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn unpremul_f32_row_neon(_t: NeonToken, buf: &mut [u8]) {
        let keep_a = alpha_lane_mask(_t);
        let (chunks, rem) = buf.as_chunks_mut::<64>();
        // 4 pixels (64 bytes) per iteration: one vdivq_f32 instead of four.
        for chunk in chunks {
            let [c0, c1, c2, c3] = chunk.as_chunks_mut::<16>().0 else {
                unreachable!()
            };
            let p0 = load_f32x4(_t, c0);
            let p1 = load_f32x4(_t, c1);
            let p2 = load_f32x4(_t, c2);
            let p3 = load_f32x4(_t, c3);
            let (r, g, b, a) = transpose4(_t, p0, p1, p2, p3);
            let (r, g, b, a) = unpremul_planes(_t, r, g, b, a);
            let (q0, q1, q2, q3) = transpose4(_t, r, g, b, a);
            store_f32x4(_t, c0, q0);
            store_f32x4(_t, c1, q1);
            store_f32x4(_t, c2, q2);
            store_f32x4(_t, c3, q3);
        }
        for px in rem.as_chunks_mut::<16>().0 {
            store_f32x4(_t, px, unpremul_px(_t, load_f32x4(_t, px), keep_a));
        }
    }

    #[cfg(feature = "experimental")]
    #[rite]
    pub(in crate::bytes) fn unpremul_f32_copy_row_neon(_t: NeonToken, src: &[u8], dst: &mut [u8]) {
        let keep_a = alpha_lane_mask(_t);
        let n = src.len().min(dst.len());
        let (s_chunks, s_rem) = src[..n].as_chunks::<64>();
        let (d_chunks, d_rem) = dst[..n].as_chunks_mut::<64>();
        for (s, d) in s_chunks.iter().zip(d_chunks.iter_mut()) {
            let [s0, s1, s2, s3] = s.as_chunks::<16>().0 else {
                unreachable!()
            };
            let [d0, d1, d2, d3] = d.as_chunks_mut::<16>().0 else {
                unreachable!()
            };
            let p0 = load_f32x4(_t, s0);
            let p1 = load_f32x4(_t, s1);
            let p2 = load_f32x4(_t, s2);
            let p3 = load_f32x4(_t, s3);
            let (r, g, b, a) = transpose4(_t, p0, p1, p2, p3);
            let (r, g, b, a) = unpremul_planes(_t, r, g, b, a);
            let (q0, q1, q2, q3) = transpose4(_t, r, g, b, a);
            store_f32x4(_t, d0, q0);
            store_f32x4(_t, d1, q1);
            store_f32x4(_t, d2, q2);
            store_f32x4(_t, d3, q3);
        }
        for (s, d) in s_rem
            .as_chunks::<16>()
            .0
            .iter()
            .zip(d_rem.as_chunks_mut::<16>().0)
        {
            store_f32x4(_t, d, unpremul_px(_t, load_f32x4(_t, s), keep_a));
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
    #[cfg(feature = "experimental")]
    macro_rules! neon_inplace_impl {
        ($name:ident, $row:ident) => {
            #[arcane]
            pub(in crate::bytes) fn $name(t: NeonToken, b: &mut [u8]) {
                $row(t, b);
            }
        };
    }

    neon_copy_impl!(convert_u8_to_u16_impl_neon, convert_u8_to_u16_row_neon);
    neon_copy_impl!(convert_u16_to_u8_impl_neon, convert_u16_to_u8_row_neon);
    #[cfg(feature = "experimental")]
    neon_copy_impl!(convert_u8_to_f32_impl_neon, convert_u8_to_f32_row_neon);
    #[cfg(feature = "experimental")]
    neon_copy_impl!(convert_f32_to_u8_impl_neon, convert_f32_to_u8_row_neon);
    #[cfg(feature = "experimental")]
    neon_copy_impl!(convert_u16_to_f32_impl_neon, convert_u16_to_f32_row_neon);
    #[cfg(feature = "experimental")]
    neon_copy_impl!(convert_f32_to_u16_impl_neon, convert_f32_to_u16_row_neon);
    #[cfg(feature = "experimental")]
    neon_copy_impl!(premul_f32_copy_impl_neon, premul_f32_copy_row_neon);
    #[cfg(feature = "experimental")]
    neon_copy_impl!(unpremul_f32_copy_impl_neon, unpremul_f32_copy_row_neon);
    #[cfg(feature = "experimental")]
    neon_inplace_impl!(premul_f32_impl_neon, premul_f32_row_neon);
    #[cfg(feature = "experimental")]
    neon_inplace_impl!(unpremul_f32_impl_neon, unpremul_f32_row_neon);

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
    #[cfg(feature = "experimental")]
    neon_copy_strided!(
        convert_u8_to_f32_strided_neon,
        convert_u8_to_f32_row_neon,
        1,
        4
    );
    #[cfg(feature = "experimental")]
    neon_copy_strided!(
        convert_f32_to_u8_strided_neon,
        convert_f32_to_u8_row_neon,
        4,
        1
    );
    #[cfg(feature = "experimental")]
    neon_copy_strided!(
        convert_u16_to_f32_strided_neon,
        convert_u16_to_f32_row_neon,
        2,
        4
    );
    #[cfg(feature = "experimental")]
    neon_copy_strided!(
        convert_f32_to_u16_strided_neon,
        convert_f32_to_u16_row_neon,
        4,
        2
    );
    #[cfg(feature = "experimental")]
    neon_copy_strided!(
        premul_f32_copy_strided_neon,
        premul_f32_copy_row_neon,
        16,
        16
    );
    #[cfg(feature = "experimental")]
    neon_copy_strided!(
        unpremul_f32_copy_strided_neon,
        unpremul_f32_copy_row_neon,
        16,
        16
    );

    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn premul_f32_strided_neon(
        t: NeonToken,
        buf: &mut [u8],
        w: usize,
        h: usize,
        stride: usize,
    ) {
        strided_inplace!(premul_f32_row_neon, t, buf, w, h, stride, 16);
    }

    #[cfg(feature = "experimental")]
    #[arcane]
    pub(in crate::bytes) fn unpremul_f32_strided_neon(
        t: NeonToken,
        buf: &mut [u8],
        w: usize,
        h: usize,
        stride: usize,
    ) {
        strided_inplace!(unpremul_f32_row_neon, t, buf, w, h, stride, 16);
    }
}

pub(super) use sample_ops::*;
