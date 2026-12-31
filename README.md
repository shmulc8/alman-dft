# Can a trick from Alman’s DFT beat FFTW?

We tested a row shift from [Josh Alman’s DFT paper](https://hexagonmath.org/pdf/2612.12732v1) in C++20. It lost to FFTW at all three sizes with NEON enabled. **The conventional FFT we wrote as a control beat [FFTW](https://www.fftw.org/) at 256 × 256.** On an Apple M4 Max it took **204 µs**, ahead of FFTW at **223 µs** and our row shift at **267 µs**. FFTW won at 128 × 128 and 512 × 512.

[**Try the interactive demo →**](https://shmulc8.github.io/alman-dft/index.html#demo) · [Run the benchmark](#run-it) · [Reproduce the tables](BENCHMARKS.md)

## Why try this?

The discrete Fourier transform (DFT) tells you which frequencies make up a signal. A fast Fourier transform (FFT) computes that same result. The [1965 Cooley–Tukey FFT](https://doi.org/10.1090/S0025-5718-1965-0178586-1) takes $O(N\log N)$ operations for power-of-two lengths.

In December 2026, [Alman](https://hexagonmath.org/pdf/2612.12732v1#page=1) showed that $O(N\sqrt{\log N})$ linear gates suffice for every length, matching [OpenAI’s lower bound](https://github.com/openai/math/blob/main/preprints/The-logarithmic-exponent-of-finite-Fourier-transforms-November-24-2026/paper.pdf). Each gate combines two numbers. Moving them through memory also takes time.

## How fast is it?

| Complex 2D DFT · all with Arm NEON | 128 × 128 | 256 × 256 | 512 × 512 |
|---|---:|---:|---:|
| Row shift | 67.6 µs | 267.2 µs | 1.70 ms |
| Conventional C++ FFT | 51.8 µs | **203.9 µs** | 1.11 ms |
| FFTW | **48.0 µs** | 222.8 µs | **1.04 ms** |

Single thread, complex doubles, FFTW 3.3.11 with `PATIENT`, planning excluded. Medians of seven fresh processes per size. At each size the winner was the same in all seven runs.

The row shift initially beat our Homebrew FFTW at 256 × 256. [Changing one FFTW build flag](BENCHMARKS.md#how-to-compare-fftw-with-and-without-neon-on-apple-silicon) enabled its NEON vector routines and reversed the result. Then Codex wrote [the same NEON butterfly](src/square_ops.hpp) for both of our C++ FFTs. Only the conventional row-and-column FFT beat that FFTW build, and only at 256 × 256. [See the controls and planner checks](BENCHMARKS.md#neon-in-both-implementations).

## What did we implement?

**Row shift** (`stream`). Run an FFT down each column, rotate frequency row $k$ right by $k$ places, then run an inverse FFT down each column. On a 4 × 4 grid, row 1 goes from `[a b c d]` to `[d a b c]`. Column 0 now draws from columns `0, 3, 2, 1`. With phase factors and a transpose, [this gives the 2D DFT](https://hexagonmath.org/pdf/2612.12732v1#page=22).

**Folded circuit** (`folded`). To save gates, the paper lets several transforms share intermediate calculations. We test this with a grid and a reversed copy. The first output is correct, but some of its signal leaks into the second. [Switch **Correction** off](https://shmulc8.github.io/alman-dft/index.html#inside) to see the interference. With correction, this circuit took **38.3 ms** at 256 × 256.

Both compute every DFT output. The row shift still takes $O(N\log N)$ work for $N$ total samples. We left out the paper’s full recursive construction.

## What did we optimize?

| Cumulative changes to the portable row shift | 256 × 256 |
|---|---:|
| Write the frequency rows in order, copy the rotated grid, then restore FFT order | 436.9 µs |
| Keep the FFT’s internal order and look up each row’s rotation | 387.8 µs |
| Multiply by the final phase factors while transposing the grid | 350.4 µs |
| Rotate two or four rows at a time inside the FFT passes | 311.8 µs |

Together these changes cut execution time by **28.6%** before the explicit NEON optimization. [The individual controls](BENCHMARKS.md#timing-protocol-controls-and-all-three-sizes) isolate what each step saved.

## Run it

Install CMake 3.20+, a C++20 compiler, FFTW 3 and `pkg-config`. Run from the repository root. On Apple silicon, add `-DALMAN_NEON=ON` to the first command for the explicit NEON code. [FFTW needs its own NEON build](BENCHMARKS.md#neon-in-both-implementations).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/alman_controls --pair 256 --patient --quick --plan
```

A `ratio_to_fftw` below 1 means that method won. Drop `--quick` for the optimization steps. Try `128` or `512`, or run `./build/alman ablate 4` to check the correction. On our 4 × 4 input it reduced relative L₂ error from **8.53** to **4.29 × 10⁻¹⁶**. The browser uses a different input.

The core also builds without FFTW. Run `ctest --test-dir build --output-on-failure` to check it. Node.js enables a comparison with the independent browser implementation.

## Implementation notes

<details>
<summary>Can I run a complete 1D DFT?</summary>

Yes. This command computes and prints all 72 complex output bins. It uses the explicit cell circuit and checks every bin against the direct DFT.

```sh
./build/alman run 72 --good-first --levels 0 --mode cells --gamma --dump
```

The relative L₂ error was $6.8\times10^{-16}$ on the default input. At 1,048,576 points the streamed 1D transform took **731 ms** versus **11.3 ms** for Homebrew FFTW with `MEASURE`. See [the measurements and commands](BENCHMARKS.md).

**How far does this follow the paper?** We use two copies, finite schedules and small Walsh–Hadamard transforms. [Lemma 7.4](https://hexagonmath.org/pdf/2612.12732v1#page=23) groups cyclic factors in multiples of $M^{20}$. Even at $M=2$, one nonempty group of binary factors has at least 1,048,576 factors. Unused positions can represent zeros. Our code skips unused positions and uses a finite schedule in place of the full recursion. The factor count describes the proof’s packing scheme. It gives no memory lower bound.

Alman’s proof builds on [earlier results including Halit Ziya Kartal’s](https://bigospeedrun.com/exact-dft/).

</details>

<details>
<summary>Why the row shift gives the 2D DFT</summary>

Let $\omega=e^{-2\pi i/m}$ for an $m\times m$ grid. The [C++ kernel](src/kernel.cpp) multiplies input $(a,b)$ by $\omega^{ab}$ and applies a column FFT. The shift sends frequency row $k$ from column $a$ to column $u=a+k$ modulo $m$.

Consider position $(u,v)$ just before the final transpose. The forward FFT, the unnormalized inverse FFT and the two phase factors together give each input the weight

$$\omega^{ab+kb-kv+uv}=\omega^{ub+av}, \qquad k=u-a.$$

That’s the 2D DFT coefficient for frequency $(v,u)$. The transpose puts the two indices back in order.

</details>

<details>
<summary>Four modes, 1D and 2D examples, and custom input</summary>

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

To run the demo offline, open `docs/index.html` in a browser. Choose **Skip the row shift** and compare the original image with the one rebuilt from its frequencies. Restore the shift, expand **See the row shift and check the numbers**, then turn **Correction** off to see the two copies interfere. The browser evaluates the leakage independently in a Fourier basis. **Save this signal** exports the exact complex samples for `--input`. The CLI uses a different random signal by default.

</details>

<details>
<summary>How the folded circuit avoids a 16 TiB array</summary>

An explicit test of equation (E.3) has two data indices and three auxiliary cell indices, each of length $m$. At 16 bytes per complex double, one such array has size $16m^5$. At $m=256$ that works out to 16 TiB. This is a calculated size for one choice of expansion. The measured process peak is listed separately below.

Take the Fourier transform in the second data coordinate only. On frequency row $\eta$, the phase $K_p$ becomes a circular shift by $p\eta$ positions in the first coordinate. The three displacements restore the auxiliary cells. For the two-copy calculation, the remaining terms can be evaluated by summing over residue classes. The code for [one live column](src/phase.cpp) derives the recurrence and [the cell implementation](src/cell.cpp) supplies an independent small-scale check.

| Array or measurement at $m=256$ | Size |
|---|---:|
| One explicit cell array, calculated | 16 TiB |
| One data plane, 256 × 256 | 1 MiB |
| One control block, 4 rows × 256 entries × 8 labels | 128 KiB |
| Whole `ablate 256` process, measured with macOS `/usr/bin/time -l` | 14.5–14.9 MiB |

The process includes buffers for both copies, working storage, input, output and direct validation. For a side-by-side test that really allocates the explicit array, run `./build/alman phase 16`. That array alone takes 16 MiB.

On the 256 × 256 correction test, `./build/alman ablate 256` reduced the relative L₂ error against a direct separable DFT from **64.04** to **3.70 × 10⁻¹⁵**.

</details>

<details>
<summary>Source guide, test coverage and limitations</summary>

- [Cyclic reduction](src/cyclic.cpp) uses central binomial lengths, CRT permutations and tiled chirp convolutions. The normal executor combines the four sign projections algebraically. `--reversible` expands them and evaluates the three outer shears. [The synchronized two-factor check](src/joint.cpp) accepts four independent input copies for two coprime prime powers of order at most 32.
- [Paired factors](src/dyadic.cpp) implement the signed involution in (7.1). [Row passes](src/rows.cpp) correct the triangular leakage. [The phase network](src/phase.cpp) evaluates the majority and erasure terms on live columns, with an option to expand the signed matching operators. [The streamed kernel](src/kernel.cpp) evaluates the contracted square identity directly.
- [Tests](tests/) cover arbitrary initial control data, comparisons with explicit cells, leakage before correction, direct DFTs, the independent browser calculation and optional FFTW checks.

The numerical checks apply to the tested inputs. A general floating-point error bound remains open for this implementation.

</details>
