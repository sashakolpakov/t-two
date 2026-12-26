# Reproducing the weighted grids, dense crossover and block products

Copy [t-two-repro.pyz](../t-two-repro.pyz) to a writable directory. This single file contains the CUDA and Metal programs, inputs described by seeds, archived measurements, counters and checks. Use Python 3.11 or newer with assertions enabled. Run each example from the directory containing the file. Each output path must be new.

## Confirm both baselines on fresh inputs

For §§20.20–20.21, use `cuda --suite confirm`. The primary benchmark is the [72 paired rounds](../bridge/grid/leaf10/confirm-rounds.csv) on RTX A6000s. Each of six comparisons has four rounds on each of three seeds (64001, 64002 and 64003), held out from tuning. Consecutive rounds reverse execution order. The sparse case also permutes the row, inner and column indices for each seed.

| Product | Fused Strassen control | Grid GPU time saved | Direct control | Grid / direct GPU time |
|---|---|---:|---|---:|
| §20.20 cycle 32,768 | Shared depth 8 | **32.88%** | Direct paths | 7.19× |
| §20.21 dense 16,384 | Depth 11 | **60.88%** | cuBLAS | 5.12× |
| §20.21 dense 20,480 | Depth 11 | **57.27%** | cuBLAS | 4.30× |

The [grid](../bridge/grid/leaf10/confirm.csv) won all 36 rounds against the trees chosen to minimize arithmetic. Direct multiplication won its 36 rounds. Each control has a separate paired measurement of the grid. These results cover complete resident FP32 products after setup.

The first two commands work offline. The others run individual orders and check a live result. Use NumPy and CuPy on the GPU host.

~~~sh
python3 -B -S t-two-repro.pyz verify --output archived
python3 -B -S t-two-repro.pyz cuda --suite confirm --dry-run
python3 -B t-two-repro.pyz cuda --suite confirm --orders 16384 --gpu 0 --output test-dense
python3 -B t-two-repro.pyz cuda --suite confirm --orders 20480 --gpu 1 --ssh user@host --remote-dir t-two --output test-large
python3 -B t-two-repro.pyz cuda --suite confirm --orders 32768 --gpu 0 --output test-cycle
python3 -B -S archived/selected-grids.pyz --check confirm --orders 32768 --results test-cycle
~~~

Run `python3 -B t-two-repro.pyz inputs` to check all 18 input hashes with NumPy on the CPU. Add `--ssh user@host --remote-dir t-two` to check the intended GPU host. Allow space in host memory for one 1,600 MiB array. For seed 64001 we observed a one-step FP32 difference between M5 macOS and x86-64 Linux at index 1,717,586 despite matching NumPy 2.4.4 versions. Live confirmation checks the first 8 MiB before planning and all hashes before accepting a replay. The offline `verify` command and Metal experiments run independently of this check.

The live results have the same format as `archived/selected/confirm*.csv` and `confirm-*.json`. Omit `--orders` for all three on one GPU. Match the order list when rechecking a subset. Inputs and output digests must match exactly. Changes of device, cuBLAS or random generator can prevent bitwise replay even when the FP64 tolerance is met. Timings can vary. Each live invocation needs a fresh output directory. For SSH, one invocation per order lets completed results survive a failure at another order.

The dense tests need a 48 GiB GPU, at least 64 GiB of available host RAM and 7 GiB of free space for the map bank. The largest dense kernel requests 81,600 bytes of dynamic shared memory per block. The cycle needs 70,848 bytes per block. Its grid workspace includes both sets of retained tables (29.51 GiB total). Input, output, validation and library storage are additional.

[Protocol and results](../bridge/grid/leaf10/confirmation.md) · [By input](../bridge/grid/leaf10/confirm-seeds.csv) · [By round](../bridge/grid/leaf10/confirm-rounds.csv)

## Replay the earlier dense stage study

Use `--suite prefix` for the [two-seed experiment](../bridge/grid/leaf10/README.md) that isolates fusion and prefix grouping. It compares the selected dense grid with fused depth-eleven Strassen using seeds 20261222 and 20261223. The first seed was used for tuning. Keep its eight paired rounds per order and separate instrumented calls outside the 72-round benchmark.

~~~sh
python3 -B t-two-repro.pyz cuda --suite prefix --orders 20480 --output dense-local
python3 -B t-two-repro.pyz cuda --suite prefix --orders 16384 --gpu 1 --ssh user@host --remote-dir t-two --output dense-remote
~~~

Omit `--orders` for both sizes in sequence. A 48 GiB RTX A6000 with
NumPy, CuPy and matching CUDA libraries ran the experiments. The
20,480 case uses 37.84 GiB of grid workspace plus 4.69 GiB of arrays
and 81,600 bytes of dynamic shared memory per block. Allow additional
device space for the CUDA context and libraries. The input and FP64
reference copies live on the host. Use a host with at least 64 GiB
of available RAM and room for the temporary 7 GiB map bank.

The run creates `prefix.csv` for the eight paired rounds per order,
`prefix-stages.csv` for separate instrumented calls, and one
`prefix-N.json` per order. Use the offline command below to export the
archived versions in `tables/selected/`. Both schedules must reproduce
the archived output hashes on each seed. A change in the random number
stream or floating-point implementation can fail this check.

## Replay the earlier cycle timings and hardware counters

Use `--suite tiled` for the [two-seed cycle study](../bridge/grid/traffic/README.md#cache-tiling-on-the-same-cycle). At order 32,768, it pairs the tiled grid with the previous projection, fused depth-eight Strassen and direct paths. The stage breakdown and counter predictions use this earlier session. The [separate SSH package repeat](runs/README.md#tiled-cycle-over-ssh) reuses the same two seeds.

```sh
python3 -B -S t-two-repro.pyz verify --output tables
python3 -B t-two-repro.pyz cuda --suite tiled --output fresh
python3 -B t-two-repro.pyz cuda --suite tiled --ssh user@host --remote-dir t-two --output remote
```

The first command exports the earlier timings in `tables/selected/tiled-pairs.csv`, the stage times in `tiled-stages.csv` and the hardware measurements in `tiled-transfer.csv`. The other commands are alternatives for new measurements. Each requires a CUDA host with NumPy, CuPy, a 48 GiB GPU and at least 70,848 bytes of dynamic shared memory per block. Use `--gpu` to change the default card 0. The SSH example uses an existing writable directory on the host.

The embedded [weighted-grid runner](../bridge/selected-grids.pyz) fixes the two seeds and order. The tiled suite saves `tiled-events.json` and the checked CSVs in the output's `tables/` directory. Use `--suite projection` for §20.19. It writes `cycle-events.json`. The timing includes input transforms, products and recovery on resident FP32 arrays. Setup and checks are excluded. The first seed was also used to tune the schedule.

For the optional hardware replay, use the copy exported by the first command on the same GPU as the timing run. The profiling session needs permission to read GPU counters, CUPTI 12.9, CUDA headers and g++ with C++17. See the [counter protocol](../bridge/grid/traffic/README.md#reproduce-the-shared-projection) for environment variables. The second command below works offline with the two JSON files.

```sh
python3 -B tables/selected-grids.pyz --run tiled-traffic --events fresh/tiled-events.json --output profile
python3 -B -S tables/selected-grids.pyz --check tiled --events fresh/tiled-events.json --counters profile/tiled-counters.json --output checked
```

## Check the paper without a GPU

```sh
python3 -B -S t-two-repro.pyz verify --output tables
```

This uses only the standard library. Omit `--output tables` for a console check. The verifier checks the bundled file hashes and the Metal assets, counts the CUDA schedules from source, reruns the finite weighted certificate and regenerates the timing tables from the archived rounds.

| Output | What to compare |
|---|---|
| `selected/confirm.csv`, `selected/confirm-seeds.csv`, `selected/confirm-rounds.csv` | Six paper comparisons, by-seed results and all 72 rounds for §§20.20–20.21 |
| `confirm-ssh/` | Later SSH check of the same three sparse inputs, with 24 rounds distinct from the main 72 |
| `latest-hs2.csv` | Most recent complete HS2 sessions for §18, with a source for each of 12 comparisons |
| `metal-check.csv`, `metal-final.csv` | Two single-input M5 checks, each with eight rounds on seed 20261222 |
| `selected-ssh/` | Earlier tiled-cycle SSH repeat on the two original inputs, with separate times and stage diagnostics |
| `selected/` | Checked tables for 42 selected-grid comparisons, the two dense stage studies and records, calibration tables and raw event and counter files for the two cycle follow-ups |
| `selected-grids.pyz` | Standalone copy of the embedded runner for new trials, counter replay or checking separate records |
| `counts.csv` | Map coefficients per position, additions, subtractions, nonunit scales, classical dot products and total savings against HS2 |
| `weighted-bound.json` | Separate finite certificate for the 24.73% weighted-grid theorem |
| `original.csv`, `summary.csv`, `inputs.csv` | Twelve original two-method comparisons, their repeats and the individual repeat inputs |
| `package.csv` | Separate dense trials with the single-file runner on M5 and A6000 |
| `warmups.csv`, `stages.csv` | The startup check and separately instrumented Gaussian products |
| `sweep.csv` | Three-program experiments by session, order, card and clock |

## Measure on this machine

For the Apple M5 run use macOS, NumPy, Xcode command-line tools, Metal and the required SIMD-group layout. The program probes the layout, allows 1,993.25 MiB for Metal buffers and needs over 1,600 MiB of temporary storage. It checks every output against an FP64 reference. It reports separately whether input and output bytes match the original platform.

```sh
python3 t-two-repro.pyz metal --output metal-run
python3 t-two-repro.pyz metal --suite masks --output metal-masks
```

Metal runs general × general at 10,240 with seeds 20261222, 20261223 and 20261224. Use `--seed 20261222` for one input. The masks suite compares each of the three block patterns with HS2 at the same size using seeds 20261222 and 20261223.

For NVIDIA use a working CUDA driver, cuBLAS, NumPy and a compatible CuPy installation. The A6000 environment used NumPy 2.4.4 and CuPy 14.3.0. Check the sizes without a GPU first. Reserve one idle device and run one experiment at a time.

```sh
python3 t-two-repro.pyz cuda --suite sweep --dry-run
python3 t-two-repro.pyz cuda --output cuda-pairs
python3 t-two-repro.pyz cuda --suite warmup --output cuda-warmup
python3 t-two-repro.pyz cuda --suite stages --output cuda-stages
python3 t-two-repro.pyz cuda --suite masks --output cuda-masks
python3 t-two-repro.pyz cuda --suite sweep --orders 10240 20480 40960 --output cuda-replay
```

The original pairs, warmup, stages and masks suites use seeds 20261222 and 20261223, eight matched rounds per input, and orders 10,240 and 20,480 except for warmup at 10,240 only. The free device memory checks require 12 and 27 GiB respectively. The default `pairs` compares D2 and HS2. The warmup suite adds five more untimed calls per method. The stages suite inserts CUDA events between launches. The masks suite compares each of three ten-by-ten block patterns against dense HS2.

The sweep adds a single direct cuBLAS call and shuffles the selected orders. It uses seed 20261227 by default. With no order selection it runs 10,240, 20,480, 30,720 and 40,960, requiring 8, 22, 42 and 42 GiB free on the GPU respectively. The last size also needs 16 GiB of available host memory for the tiled reference and overhead. Use `--orders 10240` to try one size, `--seed` for one input, and `--gpu` to select one physical CUDA device. Without `--gpu` the first visible device is used.

## Measure over SSH

```sh
python3 t-two-repro.pyz cuda --ssh user@host --output from-gpu
python3 t-two-repro.pyz metal --ssh user@mac --seed 20261222 --output from-mac
```

The client needs only Python and OpenSSH. Configure the GPU dependencies on the host. Use a host with a POSIX-compatible login shell. Set `--remote-dir t-two` to use an existing writable directory, `--python /path/to/venv/bin/python` to choose the remote interpreter, or `--env-file /path/to/env.sh` to source a trusted setup script after changing directories. The default directory is the remote login directory. The launcher streams the same archive over SSH, runs in a temporary directory there, removes that directory on normal exit and brings the result files back to the requested local directory. Setup and retrieval fall outside all benchmark timers. No remote checkout is needed.

## Reading the results

Each saving is the median of `100 * (1 - candidate / control)` within paired rounds. For the weighted trials the candidate is the grid. For dense D2 versus HS2 it is D2. The two time columns are separate medians. GPU measurements include both operand maps, products and reconstruction on resident data. Compilation, input generation, warm-ups and FP64 checks are outside timing.

Read `confirm.csv` for the paper benchmark. The other weighted suites have their own filenames above. The original D2 and mask suites write raw JSON and `summary.csv`, with `stages.csv` for the profiler. Use pooled rows for multiple seeds within a single comparison. Some filenames preserve the original device label for compatibility. Read the device field inside each JSON for the actual hardware.

For the two CUDA programs let m = n/20 and h = n/8. Counting each add, subtract and multiplication once gives (7980m + 30121)m² for D2 and (686h + 1331)h² for HS2. The full savings grow from 25.12% to 25.44% across the sweep. In the latest complete HS2 sessions D2 took 5.93% longer at 10,240 and saved 9.94% at 20,480 on A6000. On M5 at 10,240 it saved 8.62% over 24 pairs. The three-way sweep on card 0 saved 19.47% against HS2 at 40,960. The data bracket a change of sign. Timings vary with hardware, clocks, competing load and libraries. Neither the timing comparison nor these two fixed schedules optimize over all Strassen depths.

## Inspect or rebuild

```sh
python3 -m zipfile -e t-two-repro.pyz unpacked
```

From the checkout's `matrix-multiplication/networks` directory, use the commands below with NumPy installed. The builder regenerates the plans, checks their recorded hashes and uses fixed ZIP timestamps and ordering. The main build requires a current `bridge/selected-grids.pyz`. Regenerate the inner archive when its sources or records change. The check compares a fresh build byte for byte on the same toolchain, verifies the records and checks the published CSV exports.

```sh
python3 -B -S bridge/bundle.py --write
python3 -B -S bridge/test_package.py
python3 -B repro/build.py --force
python3 -B repro/build.py --check
python3 -B -S repro/test_release.py
shasum -a 256 -c t-two-repro.pyz.sha256
```
