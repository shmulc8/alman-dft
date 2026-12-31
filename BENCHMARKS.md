# Reproduce the benchmarks

[Back to the results](README.md#how-fast-is-it) · [C++ comparison driver](app/controls.cpp)

Run the commands from the repository root after [building the project](README.md#run-it).

## Timing protocol, controls and all three sizes

Apple M4 Max, macOS 26.7.4, Apple Clang 21, CMake Release, FFTW 3.3.11. All methods compute unnormalized forward transforms on the same complex doubles with separate input and output buffers. The [driver](app/controls.cpp) validates the output before and after timing. Planning and calibration are excluded. These are repeated transforms with warm buffers.

For each size and build we launched seven processes with seeds 31–37. Each process times 11 batches per method in shuffled order, targeting at least 40 ms per batch. Tables report the median of the seven process medians. The C++ rows come from the Homebrew runs. FFTW’s two rows come from separate runs with the indicated library. The NEON build beat the row shift in all 21 comparisons. The highest relative L₂ error against FFTW in the 49 processes was below $5.1\times 10^{-16}$.

```sh
for seed in 31 32 33 34 35 36 37; do
  for side in 128 256 512; do
    if [ "$side" = 256 ]; then
      ./build/alman_controls --pair 256 --seed "$seed" --patient --plan
    else
      ./build/alman_controls --pair "$side" --seed "$seed" --patient --plan --quick
    fi
  done
done
```

`--quick` compares FFTW, `stream` and `rowcol`. Omit it for the optimization steps. Add `--raw` to keep batch times. Use `--plan` to see the linked FFTW version and the selected routines.

The [conventional control](app/controls.cpp) transforms eight rows at a time. It combines the first column butterflies with loading those rows. It uses the [same radix-2 and radix-4 operations](src/square_ops.hpp) as our row-shift code. We chose the eight-row tile in preliminary runs and timed the final implementations on new seeds.

| Mode | Difference at 256 × 256 | Median | Process range |
|---|---|---:|---:|
| `literal` | Natural row order, separate rotation, scaling and transpose | 436.9 µs | 436.6–437.8 µs |
| `ordered` | Skip both row reorderings | 387.8 µs | 386.7–388.0 µs |
| `split` | Keep FFT order and fuse only the output scaling and transpose | 350.4 µs | 350.1–350.9 µs |
| `inplace` | As in `split`, with an in-place rotation and half a row of scratch | 347.3 µs | 346.9–348.5 µs |
| `center` | Keep FFT order and fuse only the rotation with the FFT passes | 348.6 µs | 347.9–348.9 µs |
| `combined` | Fuse both the rotation and the output steps | 311.8 µs | 311.3–312.2 µs |
| `stream` | Production row shift, including scratch allocation and counters | 312.2 µs | 311.6–312.9 µs |
| `rowcol_split` | Conventional 2D transform with separate row and column passes | 283.6 µs | 283.4–283.9 µs |
| `rowcol` | Conventional 2D transform with the first column stage folded into the row loads | 261.1 µs | 261.0–261.7 µs |
| `fftw` | Homebrew FFTW with `PATIENT` | 335.8 µs | 334.9–339.3 µs |

With separate scaling and transposition, fusing the rotation saved 39.2 µs. With those output steps already fused, it saved 38.6 µs. The in-place control also keeps both FFT passes in the output grid, but rotates rows in between. It took 347.3 µs. The combined implementation beat the Homebrew plan in all seven runs. Neither individual fusion did so in any of the seven.

The four row-shift variants in the README reuse preallocated scratch. The first is a literal implementation of the shift identity using FFTs, distinct from evaluating every DFT sum directly. The public `stream` call also allocates a small workspace and updates counters. The conventional FFT uses a preallocated tile. Timing differences between versions include the memory layout, data movement and compiler decisions. The measurements say which implementation won on this machine. They do not establish an advantage for one mathematical identity across CPUs.

## How to compare FFTW with and without NEON on Apple silicon

The installed Homebrew 3.3.11 build lacked FFTW’s explicit NEON routines. The compiler can still vectorize ordinary C code. We built [FFTW 3.3.11](https://fftw.org/fftw-3.3.11.tar.gz) twice using the same compiler and flags. These commands use temporary prefixes and leave your installed library alone.

```sh
root=$(mktemp -d)
(
set -eu
curl -fsSL https://fftw.org/fftw-3.3.11.tar.gz -o "$root/fftw.tar.gz"
echo "5630c24cdeb33b131612f7eb4b1a9934234754f9f388ff8617458d0be6f239a1  $root/fftw.tar.gz" | shasum -a 256 -c -
tar -xzf "$root/fftw.tar.gz" -C "$root"
for flag in disable enable; do
  mkdir "$root/build-$flag"
  (
    cd "$root/build-$flag"
    CC=clang CFLAGS='-O3 -mcpu=native' "$root/fftw-3.3.11/configure" \
      --prefix="$root/$flag" --enable-armv8-cntvct-el0 \
      --disable-fortran --enable-shared --disable-static "--$flag-neon"
    make -j8
    make install
  )
done
)
```

On macOS with dynamically linked FFTW, compare the builds using the same executable. For the original 256 × 256 check we ran

```sh
for seed in 17 18 19 20 21; do
  for flag in disable enable; do
    DYLD_LIBRARY_PATH="$root/$flag/lib" ./build/alman_bench \
      --pair 256 --mode stream --patient --seed "$seed" --samples 11 --ms 40
  done
done
```

Across five paired runs the median for the row shift was 314.1 µs with either library. FFTW took 340.0 µs without NEON and 222.9 µs with NEON. This check used the same executable from [the initial benchmark revision](https://github.com/shmulc8/alman-dft/tree/5aa41ad497d119b6c72cfb4fc4eb290268c8d17a). The loop above also works on the current checkout. We shuffled library order in the measured runs. Check for `fftw-3.3.11-neon` in the version line and `_neon` in the plan below.

```sh
for seed in 31 32 33 34 35 36 37; do
  for side in 128 256 512; do
    DYLD_LIBRARY_PATH="$root/enable/lib" ./build/alman_controls \
      --pair "$side" --patient --quick --plan --seed "$seed"
  done
  DYLD_LIBRARY_PATH="$root/enable/lib" ./build/alman_controls \
    --pair 256 --patient --quick --fftw-no-simd --seed "$seed"
done
```

At 256 × 256 the NEON build took **223.0 µs** with its usual planner and **336.4 µs** when we disabled FFTW’s SIMD routines in that same library. The flag affects FFTW only. The planner can choose a different execution strategy when its available routines change.

## Does the FFTW planner matter?

Yes. At 256 × 256 even the NEON build lost to the row shift with `ESTIMATE`. With any of the three measured planning settings it won. These are execution times after planning. If a program will use the plan only once, planning cost also matters.

| Planner | Homebrew FFTW | NEON FFTW | Row shift | Conventional C++ FFT |
|---|---:|---:|---:|---:|
| `ESTIMATE` | 1,170.8 µs | 841.2 µs | 312.0 µs | 261.1 µs |
| `MEASURE` | 363.5 µs | 251.1 µs | 312.3 µs | 262.1 µs |
| `PATIENT` | 335.4 µs | 222.3 µs | 312.7 µs | 261.2 µs |
| `EXHAUSTIVE` | 333.7 µs | 222.1 µs | 312.2 µs | 261.3 µs |

We timed the C++ columns alongside the NEON build. We used five processes per build and setting with seeds 41–45, except for `EXHAUSTIVE`, which used three with seeds 51–53. Batch settings match the main table. This separate set of runs explains the small differences from the README.

```sh
for planner in estimate measure patient exhaustive; do
  for index in 1 2 3 4 5; do
    seed=$((40 + index))
    if [ "$planner" = exhaustive ]; then
      if [ "$index" -gt 3 ]; then break; fi
      seed=$((50 + index))
    fi
    ./build/alman_controls --pair 256 --quick --plan "--$planner" --seed "$seed"
    DYLD_LIBRARY_PATH="$root/enable/lib" ./build/alman_controls \
      --pair 256 --quick --plan "--$planner" --seed "$seed"
  done
done
```

## Folded circuit and the million-point 1D transform

The two-copy circuit took 9.36 ms, 38.3 ms and 157 ms at sides 128, 256 and 512. We used the Homebrew library with `PATIENT`, 11 samples, 40 ms batches, seeds 17–21 at 256 and seed 17 at the other sizes.

For a 1D transform of 1,048,576 points, our streamed implementation took **731 ms** and Homebrew FFTW took **11.3 ms** with `MEASURE`. A 1D transform and a square 2D transform are different operations even when they have the same sample count.

```sh
for seed in 17 18 19 20 21; do
  ./build/alman_bench --pair 256 --mode folded --patient --seed "$seed" --samples 11 --ms 40
done
for side in 128 512; do
  ./build/alman_bench --pair "$side" --mode folded --patient --samples 11 --ms 40
done
./build/alman_bench --n 1048576 --cyclic --levels 1 --mode stream --measure --samples 5 --ms 20
```
