# Can a 16 TiB Fourier step fit on a laptop?

**Yes.** For a 256 × 256 complex signal, writing out one intermediate array in this experiment would take **16 TiB**. The C++ program evaluates the same phase and its two-copy correction a few rows at a time. The complete check peaked below **16 MiB** of resident memory in three local runs.

[**Try the interactive demo →**](https://shmulc8.github.io/alman-dft/) · [Build it](#run-it) · [FFTW timings](#how-fast-is-it) · [Paper](https://hexagonmath.org/pdf/2612.12732v1)

This is a finite implementation of identities from Josh Alman’s [*Optimal-Size Linear Circuits for the Walsh-Hadamard Transform and all Finite Abelian Fourier Transforms*](https://hexagonmath.org/pdf/2612.12732v1), especially §§7.2–7.4 and Appendices E and G. The paper counts gates in a complex linear circuit. This project measures runtime, memory and floating-point error. It **does not establish** an $O(N\sqrt{\log N})$ software algorithm.

## Run it

The core needs CMake 3.20 or newer and a C++20 compiler. FFTW 3 and `pkg-config` enable the optional benchmark. Node.js enables an additional cross-check of the browser demo.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/alman ablate 256
```

The last command runs the folded circuit twice on a deterministic input and checks it against a direct separable DFT. With the correction off, the relative L₂ error was **64.04**. With it on, the error was **3.70 × 10⁻¹⁵**. The off case measures leakage from the first copy into the second. No noise is injected.

Open [`docs/index.html`](docs/index.html) locally to run the demo offline. The browser evaluates the leakage independently in a Fourier basis. **Save this signal** exports the exact complex samples for `--input`. The CLI uses a different random signal by default.

## Where the memory goes

An explicit test of equation (E.3) has two data indices and three auxiliary cell indices, each of length $m$. At 16 bytes per complex double, one such array has size $16m^5$. At $m=256$ that works out to 16 TiB. This is a calculated size for one choice of expansion. It is neither an FFT memory requirement nor a measured peak.

Take the Fourier transform in the second data coordinate only. On frequency row $\eta$, the phase $K_p$ becomes a circular shift by $p\eta$ positions in the first coordinate. The three displacements restore the auxiliary cells. For the two-copy calculation, the remaining terms can be evaluated by summing over residue classes. The code for [one live column](src/phase.cpp) derives the recurrence and [the cell implementation](src/cell.cpp) supplies an independent small-scale check.

| Array or measurement at $m=256$ | Size |
|---|---:|
| One explicit cell array, calculated | 16 TiB |
| One data plane, 256 × 256 | 1 MiB |
| One control block, 4 rows × 256 entries × 8 labels | 128 KiB |
| Whole `ablate 256` process, measured with macOS `/usr/bin/time -l` | 14.5–14.9 MiB |

The process includes buffers for both copies, working storage, input, output and direct validation. For a side-by-side test that really allocates the explicit array, run `./build/alman phase 16`. That array alone takes 16 MiB.

## Four ways to run the transform

| Mode | Work performed on paired dyadic factors |
|---|---|
| `cells` | Execute the three physical cells, signed controls, recursive phase and triangular correction. Limited to pair orders through 8. |
| `folded` | Remove the cell indices analytically. Run the two-copy circuit, including its correction, in frequency stripes for a large single pair. |
| `shared` | Use exact shifts inside the sign and row schedules. No triangular batch is needed. |
| `stream` | Contract the control identities and run a forward sweep, row shifts and an inverse sweep with diagonal scalings and an index exchange. This is the default. |

```sh
# A 1D prime length. The central binomial step gives 20 = 4 × 5.
./build/alman run 41 --mode cells

# A 1D composite length. The two CRT factors 8 and 9 lead to a 4 × 4 pair.
./build/alman run 72 --good-first --levels 0 --mode cells --reversible

# Expand the signed matching operators on a small square.
./build/alman pair 4 --mode cells --gamma

# A 2D square with a million complex samples.
./build/alman pair 1024 --mode folded
```

`run N` computes a one-dimensional, unnormalized forward DFT. `pair M` computes a two-dimensional transform with $M^2$ samples, with the first index varying fastest. Both accept `--input FILE` or `--input -` for whitespace-separated real/imaginary pairs. `--dump` writes the output pairs to stdout and diagnostics to stderr. Large cases skip direct summation and say so. Use `alman_bench` to check these against FFTW.

## How fast is it?

The streamed 256 × 256 kernel took about **8% less time** than FFTW with `FFTW_PATIENT` on this machine. FFTW won at both neighboring sizes. The streamed kernel fuses the row translation with adjacent butterfly stages and still does $O(m^2\log m)$ work. The path that actually carries the two-copy correction is much slower.

| Transform | Mode | C++ time | FFTW time | Planner |
|---|---|---:|---:|---|
| 128 × 128 | stream | 77.4 µs | **74.3 µs** | PATIENT |
| 256 × 256 | stream | **313.6 µs** | 339.8 µs | PATIENT |
| 512 × 512 | stream | 1.73 ms | **1.55 ms** | PATIENT |
| 256 × 256 | stream | **313.4 µs** | 368.1 µs | MEASURE |
| 256 × 256 | folded | 38.2 ms | **0.366 ms** | MEASURE |
| 1024 × 1024 | folded | 642 ms | **8.13 ms** | MEASURE |
| 1D, 1,048,576 | stream | 731 ms | **11.3 ms** | MEASURE |

Measured on an Apple M4 Max, macOS 26.7.4, Apple Clang 21, Release build, FFTW 3.3.11. Both sides use double-precision complex data, a single thread, out-of-place forward transforms and identical inputs. Each pair of timed batches alternates execution order. Setup is reported separately. FFTW and the streamed square reuse their output buffers. Internal allocations, copies and counters are timed. All relative L₂ errors against FFTW in the table were below $7.1\times10^{-15}$.

For the streamed square, each run uses 11 samples with a 40 ms target per batch. At 256 × 256 the table reports the median of five separate process medians per planner, using seeds 17–21. The two adjacent sizes use seed 17. The remaining rows use five samples, a 20 ms target and seed 17. Timings depend on the machine, build and plan.

```sh
for seed in 17 18 19 20 21; do
  for planner in measure patient; do
    ./build/alman_bench --pair 256 --mode stream --"$planner" --seed "$seed" --samples 11 --ms 40
  done
done
./build/alman_bench --pair 128 --mode stream --patient --samples 11 --ms 40
./build/alman_bench --pair 512 --mode stream --patient --samples 11 --ms 40
./build/alman_bench --pair 256 --mode folded --measure --samples 5 --ms 20
./build/alman_bench --pair 1024 --mode folded --measure --samples 5 --ms 20
./build/alman_bench --n 1048576 --cyclic --levels 1 --mode stream --measure --samples 5 --ms 20
```

`alman_bench --suite --measure` runs a broader sweep and writes CSV to stdout. Each case validates the output before and after timing. The `ratio` column is the C++ median divided by the FFTW median. Values below 1 favor the C++ implementation.

## What the implementation covers

- [Cyclic reduction](src/cyclic.cpp) uses central binomial lengths, CRT permutations and tiled chirp convolutions. The normal executor combines the four sign projections algebraically. `--reversible` expands them and evaluates the three outer shears. [The synchronized two-factor check](src/joint.cpp) accepts four independent input copies for two coprime prime powers of order at most 32.
- [Paired factors](src/dyadic.cpp) implement the signed involution in (7.1). [Row passes](src/rows.cpp) correct the triangular leakage. [The phase network](src/phase.cpp) evaluates the majority and erasure terms on live columns, with an option to expand the signed matching operators. [The streamed kernel](src/kernel.cpp) evaluates the contracted square identity directly.
- [Tests](tests/) cover arbitrary initial control data, comparisons with explicit cells, leakage before correction, direct DFTs, the independent browser calculation and optional FFTW checks.

The examples use finite schedules, a two-copy restriction of the triangular construction and small Walsh–Hadamard primitives. They contract idle padding, markers and unused addresses. They do not instantiate the paper’s full asymptotic packing and recursive parameter hierarchy. The numerical checks apply to the tested inputs. A general floating-point error bound remains open for this implementation.
