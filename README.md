# Zero-Float Exact Certificates for Homogeneous Mono-Unstable Convex Polyhedra

**Author:** Liuning Peng (ORCID: [0009-0004-2819-1782](https://orcid.org/0009-0004-2819-1782))

Exact-arithmetic verification code, rational box covers, and improved solid witnesses for the minimum number of vertices of a homogeneous convex mono-unstable polyhedron in $\mathbb{R}^3$ (currently bracketed in $[11, 14]$).

## Prior Work & Context

- 11-vertex lower bound preprint: `https://hexagonmath.org/2612.01593v1`
- 15- and 16-vertex homogeneous pyramid minimum preprint: `https://hexagonmath.org/2612.02302v1`
- 14-vertex upper bound construction: Mattioni (`doi:10.5281/zenodo.24286668`)
- Platform submission (bracket `[11, 14]`): `https://github.com/lefttosolve2/open-math-agents/pull/298458`

## Contents & Honest Scope

The overall minimum-vertex problem remains **open** in $[11, 14]$; we do **not** claim to have closed $V=11, 12, 13$. This repository provides verified milestone artifacts:

### 1. `diam8/` — Arbitrary-$V$ Blocking-Tree $\mathrm{diam} \le 8$ Components
- `prove_diam8_tails_rational.py` & `prove_diam8_tails_audited.py`: Pure-integer outward-rounded proofs of all 5/5 tail theorems (`Thm1` for $h\le 4$, `Thm2(v1)` for $h=5$, `Thm3(v2)` for $h=6$, `Thm4_asym` for $h=7$, `Thm5_asym` for $h=8$, zero floats, `bad = 0`).
- `cover_*.json` + `verify_cover_exact.py`: **574** box-cover certificates verified with exact `fractions.Fraction` recursive hyperplane splitting (`ALL_EXACT_OK=True`), completely closing `h <= 6` and 7 of 10 `h = 7, 8` slices for arbitrary vertex count $V$. *(Note: these JSON covers store solver SDP boxes; `cert_exact_bareiss.py` provides the zero-float Bareiss Sylvester certifier converting boxes to exact multiplier certificates. The remaining 3 slices are still in progress.)*
- `templates12.py`: 22 minimal dominating templates covering all 298 $n=12$, $\mathrm{diam} \ge 9$ trees.

### 2. `v12_and_v14/` — Improved $V=14$ Rational Witnesses & $V=12$ Bareiss Suite
- `calib_v14_flat.json` and `calib_v14_slp.json`: Exact rational 3D solid homogeneous mono-unstable $V=14$ polyhedra verified with zero floating point by `verify_exact_rational.py` (`V=14, E=36, F=24`, Poincaré–Hopf `S=2, E_s=1, U=1`, strict margins `~0.005323` and `~0.005319`).
- `opt_mono_unstable_v2.c`: Fast incremental 3D convex-hull search engine (C, twin-vertex guards).
- `rigorous_concave_h_bound.py`: Afriat supporting-hyperplane concave-thickness bound analyzer.
- `prove_v12_tree_cover_v2.py`, `verify_tree_cert.py`, `verify_n12_manifest.py`, `verify_qxy_cert.py`, `verify_cover_manifest.py`, `tamper_test_cert.py`: Zero-float Bareiss Sylvester verification and dynamic-apex cover pipeline for $V=12$ trees (using pure-integer Machin-$\pi$ / Taylor bounds, zero `math`/`numpy`). *(Individual compressed `n=12` certificate bundles remain on an offline compute node and are not bundled here.)*

## Verification Commands

```bash
python3 -m py_compile diam8/*.py v12_and_v14/*.py
python3 v12_and_v14/verify_exact_rational.py --json v12_and_v14/calib_v14_flat.json
python3 v12_and_v14/verify_exact_rational.py --json v12_and_v14/calib_v14_slp.json --scale 1000000
(cd diam8 && python3 verify_cover_exact.py)
python3 diam8/templates12.py
shasum -a 256 -c SHA256SUMS.txt
```

## License

MIT License (see [LICENSE](LICENSE)).

*AI assistance disclosure:* Scripts and documentation were developed with substantial AI assistance; independent human peer review is not claimed.
