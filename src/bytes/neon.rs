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
// This does NOT apply to elementwise ops (depth conversion),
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
// Integer depth conversion
// ===========================================================================

mod sample_ops {
    use archmage::prelude::*;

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
