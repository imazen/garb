# garb benchmarks

This directory holds committed benchmark runs for garb's conversion kernels.
The `.log` files contain raw harness output. The `.meta` files record the
commit, host, date, and command for each run.

This directory is excluded from the published crate (`exclude` in `Cargo.toml`),
so it lives on GitHub only.

## What is measured, and against what

garb's SIMD path is always compared against the **naive** baseline — the obvious
`chunks_exact` loop that LLVM autovectorizes on its own. Both contenders run in
the same harness, on the same input, in the same process, so the delta isolates
the hand-written kernel from the autovectorizer. There is no external crate to
pin: the comparison is garb-SIMD vs compiler-autovec of the same operation.

| Bench | Harness | Covers |
|-------|---------|--------|
| `benches/swizzle.rs` | Criterion 0.8 | Channel swaps, expansion and stripping, alpha fill, weighted luma, and optional packed formats. |
| `benches/kernel_tiers.rs` | zenbench | Cross-layout and grayscale conversions by dispatch tier. |

## Environment

- **Local host** (the committed `.meta` files): AMD Ryzen 9 7950X (Zen 4,
  water-cooled, 128 GB DDR5), Linux.
- **Native runners** (`bench.yml`). Linux x86_64 and aarch64, macOS aarch64,
  and Windows x86_64 and aarch64. The WASM SIMD128 benchmark uses Wasmtime.
- **Build:** release/bench profile, **without** `-C target-cpu=native`. Runtime
  SIMD dispatch (archmage `cpuid` on x86-64, compile-time NEON/SIMD128 elsewhere)
  is what ships, so that is what is timed.
- **Threading:** single-threaded. garb's kernels carry no internal threading;
  each call processes the buffer on the calling thread.
- **IO:** excluded. Both harnesses allocate and fill input buffers before the
  timed region and convert into a pre-allocated output, so no allocation or IO
  is inside the measured loop.

## Reproduce

```sh
git clone https://github.com/imazen/garb && cd garb
cargo bench --bench swizzle -- --noplot
cargo bench --bench kernel_tiers
```

For a historical deinterleave run, check out the commit recorded in its
`.meta` file and use the command listed there. Garb 0.3 removed the
deinterleave API and its benchmark target.

## Committed runs

| Files | Question it answers |
|-------|---------------------|
| `deinterleave_2026-04-29.*` | Baseline deinterleave sweep, 256 px → 16 MP across cache tiers. |
| `deinterleave_f32_2026-04-29.*`, `deinterleave_rgba_f32_2026-04-29.log` | f32 RGB/RGBA plane (de)interleave. |
| `deinterleave_dispatch_cadence_2026-04-29.*` | Per-call `#[arcane]` dispatch overhead vs buffer size (breakeven point). |
| `deinterleave_2026-04-29_with_autovec.*` | Adds the autovec baseline column to the deinterleave sweep. |
| `rgb24_chunk_vs_autovec_2026-05-07.*`, `rgb48_chunk_vs_autovec_2026-05-07.*` | Does the u8/u16 hand-written chunk SIMD beat autovec? (Yes, at L1–L3 sizes.) |
| `deinterleave_autovec_vs_chunk_2026-05-07.*` | Does the f32 128-bit-XMM chunk SIMD beat `#[arcane]` autovec? (No — autovec wins; f32 hand-chunks were dropped.) |
| `deinterleave_chunk_size_choice_2026-05-07.*` | chunk4 vs chunk8 vs chunk16 sizing. |

## Reading caveats

- The zenbench `iB/s` throughput column in these runs is miscalibrated (orders
  of magnitude too large). Trust the `ns` timings and compute bytes/sec by hand.
- At ~4 MP and above, RGB24/RGB48 deinterleave is DRAM-write-bandwidth-bound;
  the SIMD compute advantage is only visible while the working set fits in L3
  (roughly ≤ 1 MP). The per-size `.log` rows show exactly where the cliff lands.
- Deinterleave runs converged at zenbench's "noisy" stop (27–32% CV on some
  sizes); treat small-size deltas that cross zero as ties.
