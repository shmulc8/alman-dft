# Can a trick from Alman’s DFT beat FFTW?

We implemented key steps of [Josh Alman’s new Fourier algorithm](https://hexagonmath.org/pdf/2612.12732v1) in C++20 and benchmarked them against [FFTW](https://www.fftw.org/), an optimized FFT library. The version with the full two-copy correction was much slower. A shortcut based on shifting rows won at **256 × 256**.

[**Try the row shift in your browser →**](https://shmulc8.github.io/alman-dft/index.html) · [Run the C++ code](#run-it) · [Reproduce the benchmarks](#reproduce-the-benchmarks)

## What changed?

The discrete Fourier transform (DFT) tells you which frequencies make up a signal. Computing every frequency separately takes $O(N^2)$ operations. The [Cooley–Tukey fast Fourier transform (FFT)](https://doi.org/10.1090/S0025-5718-1965-0178586-1), published in 1965, brought that down to $O(N\log N)$ for power-of-two lengths.

In December 2026, [Alman](https://hexagonmath.org/pdf/2612.12732v1#page=1) showed that $O(N\sqrt{\log N})$ gates suffice for every length, matching OpenAI’s lower bound. His proof builds on [earlier work including Halit Ziya Kartal’s](https://bigospeedrun.com/exact-dft/). A gate here combines two values as $au+bv$ with arbitrary complex coefficients. That count leaves out the cost of moving data through memory.

## How fast is it?

We tested two ways to compute a square 2D transform. The **folded circuit** carries two copies through the computation and cancels interference between them. The **row-shift kernel** takes one identity from §7.3, rotates each row by its frequency, and combines those rotations with the adjacent FFT stages.

| Complex 2D DFT | Folded circuit | Row-shift kernel | FFTW PATIENT |
|---|---:|---:|---:|
| 128 × 128 | 9.36 ms | 77.4 µs | **74.3 µs** |
| 256 × 256 | 38.3 ms | **313.6 µs** | 339.8 µs |
| 512 × 512 | 157 ms | 1.73 ms | **1.55 ms** |

**At 256 × 256 the row-shift kernel took 7.7% less time than FFTW** on an Apple M4 Max. FFTW won at both neighboring sizes. For a **1D** transform of 1,048,576 points, FFTW took **11.3 ms** and our streamed implementation took **731 ms**.

The row-shift kernel still does $O(m^2\log m)$ work for an $m\times m$ square. These timings measure a finite implementation of the paper’s identities. They do not demonstrate the asymptotic circuit bound in software.

## Run it

The core needs CMake 3.20 or newer and a C++20 compiler. FFTW 3 and `pkg-config` enable the optional benchmark. Node.js enables an additional cross-check of the browser demo.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/alman ablate 256
```

The last command runs the folded circuit twice on a deterministic input and checks it against a direct separable DFT. With the correction off, the relative L₂ error was **64.04**. With it on, the error was **3.70 × 10⁻¹⁵**. The off case measures leakage from the first copy into the second. No noise is injected.

After cloning the repository, open `docs/index.html` in a browser to run the demo offline. Turn **Row shift** off to skip the rotation. Turn **Correction** off to see the two copies interfere. The browser evaluates the leakage independently in a Fourier basis. **Save this signal** exports the exact complex samples for `--input`. The CLI uses a different random signal by default.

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

## Reproduce the benchmarks

The measurements used an Apple M4 Max, macOS 26.7.4, Apple Clang 21, a Release build and FFTW 3.3.11. Both sides used a single thread, identical complex doubles and out-of-place forward transforms. The driver alternates timing order and reports plan construction separately. FFTW and the streamed square reuse their output buffers. Execution times include internal allocations, copies and counters.

Each square measurement uses 11 samples with a 40 ms target per batch. At 256 × 256 each column reports the median of five fresh process medians, using seeds 17–21. The adjacent sizes use seed 17. Each C++ mode runs against its own FFTW plan. The table shows the FFTW times from the row-shift runs. At 256 × 256 the row-shift kernel won all five paired runs with `FFTW_PATIENT`.

```sh
for mode in stream folded; do
  for seed in 17 18 19 20 21; do
    ./build/alman_bench --pair 256 --mode "$mode" --patient --seed "$seed" --samples 11 --ms 40
  done
  for side in 128 512; do
    ./build/alman_bench --pair "$side" --mode "$mode" --patient --samples 11 --ms 40
  done
done
```

For comparison, these cases use `FFTW_MEASURE`. The streamed square follows the same five-run protocol. The other rows use five samples, a 20 ms target and seed 17.

| Transform | Mode | C++ time | FFTW MEASURE |
|---|---|---:|---:|
| 256 × 256 | stream | **313.4 µs** | 368.1 µs |
| 256 × 256 | folded | 38.2 ms | **0.366 ms** |
| 1024 × 1024 | folded | 642 ms | **8.13 ms** |
| 1D, 1,048,576 | stream | 731 ms | **11.3 ms** |

```sh
for seed in 17 18 19 20 21; do
  ./build/alman_bench --pair 256 --mode stream --measure --seed "$seed" --samples 11 --ms 40
done
./build/alman_bench --pair 256 --mode folded --measure --samples 5 --ms 20
./build/alman_bench --pair 1024 --mode folded --measure --samples 5 --ms 20
./build/alman_bench --n 1048576 --cyclic --levels 1 --mode stream --measure --samples 5 --ms 20
```

`alman_bench --suite --measure` runs a broader sweep and writes CSV to stdout. Each case validates the output before and after timing. The `ratio` column is the C++ median divided by the FFTW median. Values below 1 favor the C++ implementation. Relative L₂ errors against FFTW in the tables were below $7.1\times10^{-15}$. Results depend on the hardware, compiler and FFTW plan.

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

## What the implementation covers

- [Cyclic reduction](src/cyclic.cpp) uses central binomial lengths, CRT permutations and tiled chirp convolutions. The normal executor combines the four sign projections algebraically. `--reversible` expands them and evaluates the three outer shears. [The synchronized two-factor check](src/joint.cpp) accepts four independent input copies for two coprime prime powers of order at most 32.
- [Paired factors](src/dyadic.cpp) implement the signed involution in (7.1). [Row passes](src/rows.cpp) correct the triangular leakage. [The phase network](src/phase.cpp) evaluates the majority and erasure terms on live columns, with an option to expand the signed matching operators. [The streamed kernel](src/kernel.cpp) evaluates the contracted square identity directly.
- [Tests](tests/) cover arbitrary initial control data, comparisons with explicit cells, leakage before correction, direct DFTs, the independent browser calculation and optional FFTW checks.

The examples use finite schedules, a two-copy restriction of the triangular construction and small Walsh–Hadamard primitives. They contract idle padding, markers and unused addresses. They do not instantiate the paper’s full asymptotic packing and recursive parameter hierarchy. The numerical checks apply to the tested inputs. A general floating-point error bound remains open for this implementation.
