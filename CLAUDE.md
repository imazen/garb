# garb project guidance

Use the dispatched integer functions. See [docs/SIMD_TRANSITION.md](docs/SIMD_TRANSITION.md) for the branch history and migration from the float and deinterleave APIs.

## Known Bugs

- Resolved in `cc8eae35`. The native-endian word swap exchanged green and alpha on s390x. The existing in-place test reproduces this with one pixel, and the corrected byte order passes the s390x library suite. Packed expansion also overflowed its destination-size check. The length-only regression exercises the first overflowing pixel count and expects `PixelCountMismatch`. Tight-stride tests protect bytes beyond the declared image in both in-place and expanding conversions.

- Resolved 2026-11-05. `precision_policies` used experimental grayscale APIs without declaring its required Cargo feature, breaking no-default-feature CI on native and WASM targets. The grayscale APIs moved into core in 0.2.9, so the example builds without feature flags in 0.3.0. [CI run 41990539720](https://github.com/imazen/garb/actions/runs/41990539720).
