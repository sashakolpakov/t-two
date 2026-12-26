# Reproducing the papers

Start with the [87-page paper on continuous potentials and matrix multiplication](manuscript/harmonic.pdf)
for the recovered block circuits, M5 and CUDA timings, and accuracy experiments.
The [short paper](manuscript/labels.pdf) presents the arithmetic bound and
the original dense timings. In the [technical reference](manuscript/balanced-products.pdf),
Section 7 gives the six-torsor product, Section 11 counts the surviving
terms and Section 17 describes the one-pass GPU experiment.

* [Check the fresh-input experiments](#check-the-fresh-input-experiments)
* [Reproduce the dense prefix experiments](#reproduce-the-dense-prefix-experiments)
* [Reproduce the sparse cycle](#reproduce-the-sparse-cycle)
* [Verify all selected carriers](#verify-and-run-the-selected-carriers)
* [Check the hardware traffic model](#reproduce-the-traffic-calibration)
* [Verify the weighted arithmetic bound](#verify-the-weighted-arithmetic-bound)
* [Check the recorded timings without a GPU](#check-the-recorded-timings-without-a-gpu)
* [Run on Apple silicon](#run-on-apple-silicon) or [run on NVIDIA](#run-on-nvidia)
* [Check the inverse problems](#check-the-inverse-problems) or
  [check the arithmetic and original Metal comparisons](#check-the-main-comparisons)

## Check the fresh-input experiments

The [confirmation trials](matrix-multiplication/networks/bridge/grid/leaf10/confirmation.md)
are the paper’s main comparisons in §§20.20–20.21. Three seeds
(64001–64003) give separate grid versus Strassen and grid versus direct
comparisons. The stage diagnostics and traffic fit use earlier inputs.
A later [SSH replay](matrix-multiplication/networks/repro/runs/confirm-ssh/confirm.csv)
repeats the same three cycle inputs on card 0.

From `matrix-multiplication/networks/` use Python 3.11 or later. The
first three commands require only the standard library and a writable
directory. The dry run checks the plans and requested orders. It
does not measure performance.

~~~sh
shasum -a 256 -c t-two-repro.pyz.sha256
python3 -B -S t-two-repro.pyz verify --output checked
python3 -B -S t-two-repro.pyz cuda --suite confirm --dry-run
~~~

| File under `checked/` | Contents |
|---|---|
| `latest-hs2.csv` | Section 18, latest complete comparisons with HS2, 12 rows covering 200 rounds |
| `metal-check.csv`, `metal-final.csv` | Later M5 checks on seed 20261222 alone, eight pairs each |
| `confirm-ssh/` | The later three-seed SSH replay of the sparse cycle, 24 pairs with matching output hashes |
| `selected/confirm.csv` | Six comparisons. Each has its own grid times, a paired median, range, wins and peak relative errors |
| `selected/confirm-seeds.csv` | Four rounds per input, with separate estimates for each seed and each execution order |
| `selected/confirm-rounds.csv` | All 72 matched rounds on both clocks, including which method ran first |
| `selected/confirm-*.json` | Raw input and output digests, FP64 checks, execution order, timings, configuration and source hashes |
| `selected-ssh/` | Independent SSH replay of the original two-seed tiled cycle with three controls |

Run a new pair of comparisons per order on a 48 GiB A6000 with NumPy
and CuPy. The examples use the same card assignments as the new trials.
For SSH, choose a host with an existing writable `t-two` directory and
use `--python` or `--env-file` as needed. The files come back to the
local output directory after the job completes. A separate invocation
per order keeps completed results if another order fails.

~~~sh
python3 -B t-two-repro.pyz cuda --suite confirm --orders 16384 --gpu 0 --output test-16
python3 -B t-two-repro.pyz cuda --suite confirm --orders 20480 --gpu 1 --ssh user@host --remote-dir t-two --output test-20
python3 -B t-two-repro.pyz cuda --suite confirm --orders 32768 --gpu 0 --ssh user@host --remote-dir t-two --output test-cycle
python3 -B -S checked/selected-grids.pyz --check confirm --orders 20480 --results test-20
~~~

Omit `--orders` for all three on one GPU. The two dense orders reuse
a temporary map bank in that case. Use a new output directory for each
invocation. The verifier compares each method's full FP32 output digest
with its own archived result, in addition to the FP64 check. A change in
the random stream, GPU or library can prevent exact replay. The check
does not require the same timing or winner. See the [hardware requirements](matrix-multiplication/networks/repro/README.md).

**Check input portability before reserving a GPU.** Run either command
on the machine that will run CUDA. This CPU test uses NumPy and creates
one FP32 array at a time, up to 1,600 MiB. It checks all 18 input hashes.

~~~sh
python3 -B t-two-repro.pyz inputs
python3 -B t-two-repro.pyz inputs --ssh user@host --remote-dir t-two
~~~

The Linux x86-64 and M5 arm64 NumPy 2.4.4 installations differed by
one FP32 step at index 1,717,586 of seed 64001. See the
[stream test](matrix-multiplication/networks/bridge/grid/leaf10/confirmation.md#input-portability).
The live confirmation checks the first 8 MiB before planning. It
requires the full input and output hashes for exact replay. The
offline archive check and the Metal suites work independently of
this test. Each order restarts the same three pseudorandom streams.
The orders share values, so report their results separately.

## Reproduce the dense prefix experiments

For the original stage experiments in [§20.21](manuscript/harmonic.pdf#page=79), start in
`matrix-multiplication/networks/` with Python 3.11 or later.
The [combined archive](matrix-multiplication/networks/t-two-repro.pyz)
checks the full dense schedules offline with the standard library.
The last two examples run fresh experiments with NumPy and CuPy.
Use a fresh output name and an available 48 GiB RTX A6000.

~~~sh
python3 -B -S t-two-repro.pyz verify --output evidence
python3 -B t-two-repro.pyz cuda --suite prefix --orders 20480 --output large
python3 -B t-two-repro.pyz cuda --suite prefix --orders 16384 --gpu 1 --ssh user@host --remote-dir t-two --output smaller
~~~

Omit `--orders` to run both orders on the selected card. The archived
sessions used card 1 at 16,384 and card 0 at 20,480. The [runner
guide](matrix-multiplication/networks/repro/README.md) lists memory
and environment requirements.

Compare `evidence/selected/prefix.csv` with `large/prefix.csv` and
`smaller/prefix.csv`. The [diagnostic table](matrix-multiplication/networks/bridge/grid/leaf10/prefix-stages.csv)
compares the original, fused and grouped schedules. Fusion also changed
vector loads and launch geometry. The last comparison isolates grouping. Those
calls are separate from the eight balanced rounds. From a checkout,
run `python3 -B -S bridge/grid/leaf10/check.py` for source and digest
checks. The [experiment notes](matrix-multiplication/networks/bridge/grid/leaf10/README.md)
give the full protocol.

## Reproduce the sparse cycle

The [combined package](matrix-multiplication/networks/t-two-repro.pyz)
contains the selected grids, the original dense crossover and the masked
experiments. From `matrix-multiplication/networks/` run the following
with Python 3.11 or later and a new directory for each output.

~~~sh
shasum -a 256 -c t-two-repro.pyz.sha256
python3 -B -S t-two-repro.pyz verify --output tables
~~~

The offline check needs no GPU. It verifies the original experiments
and 42 selected-grid comparisons, then writes the following evidence
for the original two-seed diagnostics in [§20.20](manuscript/harmonic.pdf#page=78).
Use the [fresh-input commands](#check-the-fresh-input-experiments) for the 72 primary rounds.

| File in `tables/selected/` | What it checks |
|---|---|
| `tiled-pairs.csv` | Medians, ranges and wins from eight GPU and wall-time pairs per control, including the tuning input |
| `tiled-stages.csv` | Four separately instrumented calls per grid for inputs, products with projection and recovery |
| `tiled-transfer.csv` | DRAM and L2 measurements and predictions with order 32,768 omitted from training |
| `tiled-events.json`, `tiled-counters.json` | Raw rounds, numerical errors, source and output hashes, and separate counter readings |

Run either live command below on a 48 GiB A6000 with NumPy and CuPy.
The remote form uses SSH and an existing writable `t-two/` directory.
The package copies the results back and leaves the published records intact.
Use `--gpu 1` to select card 1, which produced the two-seed cycle results.
The default for the weighted cycle is card 0.

~~~sh
python3 -B t-two-repro.pyz cuda --suite tiled --output fresh
python3 -B t-two-repro.pyz cuda --suite tiled --ssh user@host --remote-dir t-two --output from-gpu
~~~

For §20.19 use `--suite projection`. For the tiled timing run, inspect
`fresh/tables/tiled-pairs.csv`. The three controls are fused shared
Strassen at depth eight, the previous grid and direct paths. Each pair
times the entire resident product. Direct paths won all eight of their
rounds. The original GPU runs used NumPy 2.4.4, CuPy 14.3.0 and CUDA
runtime 12.9. Different input streams or floating-point implementations
can fail the full-output digest check. The [counter replay](#reproduce-the-traffic-calibration)
is optional and uses a separate invocation.

The [SSH package check](matrix-multiplication/networks/repro/runs/README.md#tiled-cycle-over-ssh)
repeated these pairs on the same inputs. It saved 32.75% against
fused depth eight, 26.23% against the previous projection and lost
to direct paths. From the checkout, `python3 -B -S bridge/test_package.py`
checks this separate run against the original and verifies the CSV exports.

## One file for the dense crossover and block products

Download [t-two-repro.pyz](matrix-multiplication/networks/t-two-repro.pyz)
and its [SHA-256 checksum](matrix-multiplication/networks/t-two-repro.pyz.sha256),
or start at the repository root and enter `matrix-multiplication/networks`.
Use the [offline check above](#reproduce-the-sparse-cycle) once to
export all tables. To collect fresh pairs, run the hardware commands
on the corresponding devices or give the SSH destination of a host
with the dependencies. Choose a new local directory for every output.

~~~sh
python3 t-two-repro.pyz metal --output metal-pairs
python3 t-two-repro.pyz cuda --output cuda-pairs
python3 t-two-repro.pyz cuda --ssh user@host --remote-dir t-two --output remote-pairs
~~~

Compare `tables/package.csv` with the [additional 56 paired rounds](matrix-multiplication/networks/repro/runs/package.csv)
in Sections 20.1 and 20.4. Check `tables/counts.csv` against §20.2, `sweep.csv` against §20.3,
`warmups.csv` and `stages.csv` against §20.4, and `summary.csv` against
§20.5. See the [hardware check log](matrix-multiplication/networks/repro/runs/README.md)
for the additional masked and diagnostic runs. The two-method repeat
and the three-method sweep have different
orders of execution and separate estimates. `weighted-bound.json` concerns
the separate uniform 24.73% guarantee.

Use `--suite masks` on either GPU for the three block patterns. The
[package guide](matrix-multiplication/networks/repro/README.md)
covers extra warm-ups, stage timings, the four-size CUDA sweep, memory
requirements, SSH environment setup and the reproducible archive build.
The device host needs NumPy plus CuPy for CUDA or the macOS developer
tools for Metal. On SSH only the package and results move between hosts.

## Compare results by order

Open the [offline report](matrix-multiplication/networks/orders/all-orders.html)
to filter the measurements by order, device and product. The
[reconstruction guide](matrix-multiplication/networks/orders/README.md)
explains the counts in §20.6 and the certificate in §20.9.
Sections 20.10 and 20.11 give the shared weighted bound and a test for masks
of degree at most two. Sections 20.12–20.21 identify the selected circuits, compare the schedules,
count logical data accesses, calibrate against hardware counters and
test two additional cycle schedules. The per-width alternatives remain arithmetic estimates.

## Verify and run the selected carriers

The [selected-grid package](matrix-multiplication/networks/bridge/selected-grids.pyz)
contains the original six comparisons, [22 follow-up pairs](matrix-multiplication/networks/bridge/grid/sweep.md),
[three shared projection pairs](matrix-multiplication/networks/bridge/grid/traffic/cycle-pairs.csv),
[three cache tiling pairs](matrix-multiplication/networks/bridge/grid/traffic/tiled-pairs.csv),
the proof selectors, device sources and tests that reject carrier substitutions. Run it in a writable
directory. Verification needs Python 3.11 or later and no GPU.
The combined package also writes this runner to `tables/selected-grids.pyz`.
Pass `--output selected-tables` to the standalone verification command
to export its checked tables.

~~~sh
python3 -B -S selected-grids.pyz
python3 -B selected-grids.pyz --run dense --output fresh-dense
python3 -B selected-grids.pyz --run m5 --output fresh-m5
python3 -B selected-grids.pyz --run m5-shuffle --output fresh-shuffle
python3 -B selected-grids.pyz --run joins --output fresh-joins
python3 -B selected-grids.pyz --run joins-cycle --output fresh-cycle-joins
python3 -B selected-grids.pyz --run projection --output fresh-projection
python3 -B selected-grids.pyz --run tiled --output fresh-tiled
python3 -B selected-grids.pyz --run sweep --orders 10240 20480 --output fresh-sweep
~~~

Omit `--orders` to run the full seven-order sweep. Each order uses both
implementations of the same signed tree. Use a 48 GiB CUDA card for the
large trials and allow at least 8 GiB of temporary disk for the shared
host tables. The M5 jobs need NumPy and macOS developer tools.
For a remote CUDA host with NumPy and CuPy installed, copy just this file.
Use `--run single` for one block at 2,048 or `--run cycle` for the sparse
pair at 32,768. For the shared projection at 32,768 use `--run projection`.
This runs three separate pairs against fused depth eight, the earlier
grid and direct paths. Use `--run tiled` to compare the cache-tiled
grid with the same tree, the shared projection and direct paths.
Each trial needs a fresh directory.

~~~sh
host=user@host
ssh "$host" 'mkdir -p t-two'
scp selected-grids.pyz "$host:t-two/"
ssh "$host" 'cd t-two && python3 -B selected-grids.pyz --run sweep --card 0 --orders 10240 20480 --output fresh-sweep'
scp -r "$host:t-two/fresh-sweep" ./
~~~

The [selection audit](matrix-multiplication/networks/bridge/README.md) covers
the packed masks, the one-level controls, and the measured dense and cycle
grids. From `matrix-multiplication/networks/` use the source checkout for
the broader audits and to verify the package against the source.

```sh
python3 -B -S bridge/bundle.py
python3 -B -S bridge/test_package.py
python3 -B -S bridge/audit_masks.py
python3 -B -S bridge/verify.py
python3 -B -S bridge/grid/replay.py
python3 -B -S bridge/grid/m5/audit_w16.py
python3 -B -S bridge/grid/m5/audit_shuffle.py
python3 -B -S bridge/grid/sweep.py | cmp - bridge/grid/sweep.csv
python3 -B -S bridge/grid/access.py | cmp - bridge/grid/access.csv
python3 -B -S bridge/grid/stages.py
python3 -B -S bridge/policy/check.py
```

The [CUDA instructions](matrix-multiplication/networks/bridge/grid/README.md)
include local and SSH commands, memory requirements, raw logs, and checks
for changes to the selected parameters or execution plan.

## Reproduce the traffic calibration

The [calibration study](matrix-multiplication/networks/bridge/grid/traffic/README.md)
explains the data counters and the independent checks. The portable
archive verifies the measurements, estimated costs and held-order
predictions offline. In a checkout use the following from
`matrix-multiplication/networks/`.

~~~sh
python3 -B -S bridge/grid/traffic/calibrate.py
python3 -B -S bridge/grid/traffic/check_cycle.py
python3 -B -S bridge/grid/traffic/tiled_check.py
python3 -B bridge/grid/traffic/test_w16_projection.py
python3 -B bridge/grid/traffic/test_wires.py
python3 -B bridge/grid/traffic/test_locality.py
python3 -B bridge/grid/traffic/test_fit.py
python3 -B -S bridge/grid/m5/traffic/probe.py
~~~

The projection and input tests need NumPy and check packed addresses,
signed terms and the removal of unit copies on the CPU. For timing alone the GPU needs NumPy, CuPy and
a 48 GiB card with at least 70,848 bytes of dynamic shared memory per block for the tiled cycle.

Fresh counter tests require the A6000 replay environment, CUPTI 12.9 with
performance-counter access, g++ with C++17 support and the CUDA headers.
Set `CUDA_PATH` and `CUPTI_ROOT` as described in the study. These
commands work from a writable directory containing the single file.
The first two commands profile the respective cycle implementations after
their separate timing runs above. Use the same card for timing and
profiling. The next two commands
repeat the original cycle counters or the complete calibration.
The last runs a separate Metal counter probe on Apple M5.

~~~sh
python3 -B selected-grids.pyz --run tiled-traffic --events fresh-tiled/tiled-events.json --output tiled-bytes
python3 -B selected-grids.pyz --run projection-traffic --events fresh-projection/cycle-events.json --output projection-bytes
python3 -B selected-grids.pyz --run traffic --orders 32768 --output cycle-bytes
python3 -B selected-grids.pyz --run traffic --output all-bytes
python3 -B selected-grids.pyz --run m5-probe --output metal-counter-check
~~~

For a remote counter-enabled session, copy the standalone archive as
above and run both steps on the same card. These commands assume the
remote environment already has the required CUDA and CUPTI paths.

~~~sh
ssh "$host" 'cd t-two && python3 -B selected-grids.pyz --run tiled --card 0 --output events'
ssh "$host" 'cd t-two && python3 -B selected-grids.pyz --run tiled-traffic --card 0 --events events/tiled-events.json --output profile'
scp -r "$host:t-two/events" "$host:t-two/profile" ./
python3 -B -S selected-grids.pyz --check tiled --events events/tiled-events.json --counters profile/tiled-counters.json --output checked
~~~

The last command verifies the returned pair of files offline, including
matching full-output digests for the grid and both profiled controls.
Omit `--counters` for a timing-only check. Use `--check projection` with
the corresponding `cycle-events.json` and `cycle-counters.json` for §20.19.

The package requests no privilege changes. Timing alone can work on
hosts that restrict access to counters.

## Follow-up CUDA diagnostics

The following studies use additional source files in the checkout.
Their measurements are kept separate from the archived zipapp.

* [Callable CuPy plans](matrix-multiplication/networks/locality/README.md) implement the changes at fixed sizes. See [the FP32 kernel study](matrix-multiplication/networks/leaf_tune/README.md) and [the sparse controls](matrix-multiplication/networks/sparse/compact/README.md) for the underlying choices and fresh-run commands.
* [Intermediate dense orders](matrix-multiplication/networks/crossover/README.md) use regenerated versions of the original D2 and HS2 schedules. [Alternative schedules](matrix-multiplication/networks/grouped/README.md) change how D2 executes at 10,240.
* The [sparse diagnostics](matrix-multiplication/networks/sparse/diagnostics.md) cover separate CUDA events for the maps and products, two fused levels, and fixed CSR patterns with changing values. The [depth calculation](matrix-multiplication/networks/sparse/depths.md) gives exact operation counts.

From the repository root with NumPy installed, verify the records locally.

~~~sh
cd matrix-multiplication/networks
python3 -B -S orders/report.py
python3 -B -S locality/audit.py
python3 -B -S locality/exercise.py
python3 -B -S leaf_tune/audit.py
python3 -B -S sparse/compact/audit.py
python3 -B crossover/check_cuda.py
python3 -B -S cuda_map_traffic.py
python3 -B grouped/pipeline.py --check grouped/grouped-hs2.json
python3 -B grouped/pipeline.py --check grouped/pipeline-hs2.json
python3 -B grouped/recovery.py --check grouped/recovery-hs2.json
cd sparse
python3 -B -S shared_bound.py
python3 -B -S weighted_cycle.py | cmp - weighted-cycle.csv
python3 -B -S degree_two.py
python3 -B -S check_variants.py
python3 -B -S comparison.py
python3 -B -S profile_bsr.py
python3 -B csr_reuse.py --check
python3 -B csr_series.py
python3 -B rank_certificate.py
~~~

## Identify the original comparison

The submitted source for [Hexagon 2612.05811v3](https://hexagonmath.org/2612.05811v3)
is [labels.tex](manuscript/labels.tex). From the repository root, check
the version with the standard library.

~~~sh
python3 -B - <<'CHECK'
from hashlib import sha256
from pathlib import Path
digest = sha256(Path("manuscript/labels.tex").read_bytes()).hexdigest()
assert digest == "bc0f4b50ef5f682d1e37cfc580ecb9757593c1bba8b7814d499f38cb1f6104c8"
print(digest)
CHECK
~~~

The **24.17%** bound compares arithmetic against the specified Strassen
trees. The original D2 timing at 10,240 saved **10.83%** against HS2 on
the M5 with 1,993.25 MiB of shared buffers. The original CUDA test at
40,960 saved **19.47%** against HS2 and **35.05%** against cuBLAS in
a 31.14 GiB pool. Compare each replay with its own device, size and
protocol. The block experiments change the input masks.

## Verify the weighted arithmetic bound

The [new certificate](matrix-multiplication/networks/weighted-bound.json)
improves the original guarantee from 24.17% to **24.73%** for every
integer order from 8,192. A weighted grid may take one binary split
at the top. The original and revised certificates use the same class
of standard Strassen trees. From the repository root, use the Python
standard library with assertions enabled.

~~~sh
cd matrix-multiplication
python3 -B check_printed.py
python3 -B cycle_bound.py | cmp - cycle-bound.json
python3 -B -S networks/weighted_bound.py | cmp - networks/weighted-bound.json
~~~

The [weighted checker](matrix-multiplication/networks/weighted_bound.py)
prices 24,573 integer orders from 8,192 through 32,764 and verifies the
constants for the rank-48 extension. The binary split occurs in 12,564
selected plans. The saved fractions also certify 21.09% and 16.93% for
the reference with 15 and 12 block additions per split. The separate
[ten-block calculation](matrix-multiplication/networks/hexagon-bounds.csv)
uses these circuits inside each tile. With a tridiagonal left mask
and block side at least 8,192, the savings are at least 31.42%,
29.59% and 29.41% for dense, upper triangular and tridiagonal right
masks. The control uses a separate tree for each allowed path.
Its checker appears below.

## Check the recorded timings without a GPU

Use Python 3.14 with NumPy 2.4.4 and assertions enabled. Start at the
repository root. The two commands with `-S` regenerate the interactive
reports using the standard library and check their saved bytes.
The M5-specific audits require the exact Apple input stream.
On either original platform, `check_blocks.py` restores both FP32 streams
from the [recorded differences](matrix-multiplication/networks/block-streams.json).
A different NumPy build can fail a digest check.

~~~sh
cd matrix-multiplication
python3 -B -S networks/cuda_crossover.py --check
python3 -B check_confirmation_trials.py | cmp - confirmation-trials/summary.csv
python3 -B networks/hexagon_replay.py --check | cmp - networks/hexagon-replay/summary.csv
python3 -B networks/hexagon_masks.py
python3 -B networks/hexagon_bounds.py | cmp - networks/hexagon-bounds.csv
python3 -B networks/check_masked_pairs.py
python3 -B networks/hexagon_masks_metal.py --check
python3 -B networks/hexagon_paths_metal.py --check
python3 -B networks/dense_pairs_metal.py --check
python3 -B networks/dense_pairs_cuda.py --check
python3 -B networks/d2_pairs_cuda.py --check
python3 -B networks/fused_pairs_cuda.py --check
python3 -B networks/pair_report.py
python3 -B networks/check_blocks.py
python3 -B networks/confirm_thirteen.py
python3 -B networks/triangle_cuda.py
python3 -B networks/band_cuda.py
python3 -B networks/m5_trials.py --check | cmp - networks/m5-summary.csv
python3 -B check_cuda_trials.py
python3 -B check_cuda_scaling.py
python3 -B networks/check_cuda_replay.py
python3 -B -S networks/cuda_accuracy.py --check
python3 -B networks/verify.py --mode gpu
~~~

The [two-method viewer](matrix-multiplication/networks/paired-products.html)
shows all 424 paired rounds. The [summary CSV](matrix-multiplication/networks/paired-products.csv)
has one row per comparison. `pair_report.py` verifies these two files
against the trial records.

| Question | Saved measurements |
| --- | --- |
| How did D2 do against two-strip Strassen on the M5? | The [original confirmation](matrix-multiplication/confirmation-trials/summary.csv) and [exact replay](matrix-multiplication/networks/hexagon-replay/summary.csv) have eight paired rounds per input. The [MPS comparison](matrix-multiplication/networks/live-m5.json) reuses the inputs with a third method and six permutations per input. |
| What happens on the masked inputs at the original sizes? | The [two-method table](matrix-multiplication/networks/masked-pairs.csv) combines M5 [HS2](matrix-multiplication/networks/hexagon-masks/) and [path](matrix-multiplication/networks/hexagon-paths/) comparisons with [CUDA](matrix-multiplication/networks/masked-pairs-cuda/) results. The [arithmetic estimates](matrix-multiplication/networks/hexagon-bounds.csv) use a separate inner circuit. |
| Does a dense order-three formula beat one Strassen level? | The [M5](matrix-multiplication/networks/dense-pairs-m5.json) and [CUDA](matrix-multiplication/networks/dense-pairs-a6000.json) tests compare each candidate with the same control in separate sessions. |
| How did the two-method dense comparisons go on CUDA? | D2 and HS2 ran at [10,240](matrix-multiplication/networks/d2-pairs-10240-a6000.json) and [20,480](matrix-multiplication/networks/d2-pairs-20480-a6000.json). The [fused change of means](matrix-multiplication/networks/fused-pairs-a6000.json) ran against HS2 in a separate session at 20,480. |
| Does reducing the number of block products pay for packing? | The [block comparison](matrix-multiplication/networks/block-comparison.csv) combines [small](matrix-multiplication/networks/structured-m5.json) and [large](matrix-multiplication/networks/structured-m5-large.json) M5 cases with [matching shapes on CUDA](matrix-multiplication/networks/structured-a6000.json). |
| Does the 13-product result recur on new inputs? | The [Metal](matrix-multiplication/networks/thirteen-m5.json) and [CUDA](matrix-multiplication/networks/thirteen-a6000.json) confirmations use fresh seeds 29601–29603, eight paired rounds each at width 1,024. |
| What do the equilateral coefficients buy? | The [M5](matrix-multiplication/networks/triangle-m5.json) and [A6000](matrix-multiplication/networks/triangle-a6000.json) trials use the same two original inputs and 13 products as the signed circuit. |
| Do the savings persist with two tridiagonal inputs? | The [M5](matrix-multiplication/networks/band-m5.json) and [A6000](matrix-multiplication/networks/band-a6000.json) extensions use outer orders four and six and tile width 1,024. |
| Where does CUDA switch from a loss to a win? | The [interactive report](matrix-multiplication/networks/cuda-crossover.html) separates 66 original rounds from the 18 rounds on a [new seed](matrix-multiplication/networks/cuda-replay/). |
| What changes when we transform the inputs? | The [accuracy study](matrix-multiplication/networks/results/) has 38 separate CUDA records. The [interactive view](matrix-multiplication/networks/cuda-accuracy.html) reads the five centered large runs. The last command audits all 220 rounds, including stress tests. |

For each comparison, pair the times within a round, compute
`100 × (1 − candidate / control)`, then take the median. A negative
value means the candidate took longer. The raw clocks and error
measurements stay with each trial. The checks recompute the statistics
and verify recorded evidence. A new GPU run is needed to recompute
the outputs against the FP64 reference.

## Run on Apple silicon

With Metal, the Xcode command-line tools and NumPy available, run from
the repository root. Keep the original confirmation files in place.
The three-way test verifies their plans and adds direct Metal Performance
Shaders (MPS) multiplication on the same queue. It uses 1,993.25 MiB of
shared buffers plus compiler resources and validation workspace. Leave
several GiB free for temporary files.

~~~sh
cd matrix-multiplication/networks
out=$(mktemp -d)
python3 -B hexagon_replay.py --replay "$out/original"
python3 -B hexagon_masks_metal.py --run "$out/masks"
python3 -B hexagon_paths_metal.py --run "$out/paths"
python3 -B dense_pairs_metal.py --output "$out/dense.json"
python3 -B structured_metal.py --output "$out/small.json"
python3 -B m5_trials.py --large --output "$out/large.json"
python3 -B confirm_thirteen.py --device M5 --output "$out/thirteen.json"
python3 -B triangle_metal.py --output "$out/triangle.json"
python3 -B band_metal.py --output "$out/band.json"
python3 -B live_metal.py --output "$out/mps.json"
~~~

The first program compares D2 with HS2. The next two test all three
right masks, using HS2 and the path batch as separate controls. The dense
order-three test compares each candidate with one Strassen level.
Each timing uses two methods.
The [block circuit protocol](matrix-multiplication/networks/structured-metal.md)
uses tile widths 64 and 128 in `structured_metal.py`, 512 and 1,024 in
`m5_trials.py`. The next three commands run the fixed 13-product test,
its equilateral variant and two tridiagonal factors. The last runs D2,
HS2 and MPS. Check for `measured` status before quoting timings.
With no GPU, use
`python3 -B structured_metal.py --cpu-only --output "$out/plans.json"` to test
the small circuits and `python3 -B live_metal.py --check-plan` to verify the frozen
dense plans and input hashes. The [original two-way test](#run-the-fixed-comparison-on-a-mac)
has a different execution order.

## Run on NVIDIA

The dedicated dense comparisons used card 0 and the block experiments
used card 1, both RTX A6000s. The commands below show those device IDs.
On a single GPU host, replace `CUDA_VISIBLE_DEVICES=1` with
`CUDA_VISIBLE_DEVICES=0` and run each experiment separately on an
otherwise idle card. The published masked-record audit checks the ID
recorded in the original sessions.

To run the **block circuits** on an NVIDIA machine with NumPy and CuPy,
use a checkout containing the same sources as the M5 run. Start at the
repository root. This test uses a 4 GiB CuPy pool and checks for at least
7 GiB free before allocating. The first command compares each
dense formula against one Strassen level. The second runs the 40 cases
in the width sweep. The third repeats the 13-product circuit on three new
pairs. The fourth compares coefficient choices for the same 13 products.
The fifth tests two tridiagonal factors at orders 4,096 and 6,144.

~~~sh
CUDA_VISIBLE_DEVICES=0 python3 -B matrix-multiplication/networks/dense_pairs_cuda.py --output dense-new.json
CUDA_VISIBLE_DEVICES=1 python3 -B matrix-multiplication/networks/structured_cuda.py --output structured-new.json
CUDA_VISIBLE_DEVICES=1 python3 -B matrix-multiplication/networks/confirm_thirteen.py --device A6000 --output thirteen-new.json
CUDA_VISIBLE_DEVICES=1 python3 -B matrix-multiplication/networks/triangle_cuda.py --output triangle-new.json
CUDA_VISIBLE_DEVICES=1 python3 -B matrix-multiplication/networks/band_cuda.py --output band-new.json
~~~

The [portable CUDA runner](matrix-multiplication/networks/live_cuda.py)
exports the four original schedules and checks their source hashes.
Build it from the checkout root with NumPy installed. The plan check
and extraction work without a GPU.

~~~sh
work=$(mktemp -d)
python3 -B matrix-multiplication/networks/live_cuda.py --build "$work/d2.pyz"
python3 -B "$work/d2.pyz" --check-plan
python3 -B -m zipfile -e "$work/d2.pyz" "$work/plans"
echo "$work"
~~~

To compare the **ten-block products** with HS2 and the admissible paths
separately, use the exported plans on the NVIDIA host. The two CUDA
orders require at least 12 and 27 GiB of free GPU memory. Use one
otherwise idle GPU. Keep the `work` variable set to the directory
containing the archive and plans. From the checkout root, run

~~~sh
for n in 10240 20480; do
  CUDA_VISIBLE_DEVICES=0 python3 -B matrix-multiplication/networks/d2_pairs_cuda.py \
    --plan "$work/plans/$n" --output "$work/d2-pairs-$n-a6000.json"
  CUDA_VISIBLE_DEVICES=1 python3 -B matrix-multiplication/networks/masked_pairs_cuda.py \
    "$work/plans/$n" "$work/masks" --controls hs2 masked_classical
done
CUDA_VISIBLE_DEVICES=0 python3 -B matrix-multiplication/networks/fused_pairs_cuda.py \
  --plan "$work/plans/20480" --output "$work/fused.json"
python3 -B matrix-multiplication/networks/d2_pairs_cuda.py --check "$work"
python3 -B matrix-multiplication/networks/fused_pairs_cuda.py --check "$work/fused.json"
~~~

At each order the first command compares unmodified D2 with HS2 on
two dense inputs. The [masked runner](matrix-multiplication/networks/masked_pairs_cuda.py) uses
two seeds and three right masks for each control and size. Within each
of four pairs of rounds, the two methods exchange positions. It skips
existing files in the output directory. A preliminary
[four-method trial](matrix-multiplication/networks/hexagon-masks-cuda/)
with one seed at 10,240 is excluded from these two-method summaries.
The final CUDA command reuses the order-20,480 plan to compare the
fused change of means with HS2 on two dense input pairs. It keeps
the two additional FP32 input buffers for the transformed product.

For the **dense D2 comparison** only the portable archive is needed.
The original host used Python 3.12, NumPy 2.4.4 and CuPy 14.3.0 for
CUDA 12. Choose a free GPU and an unused output name. The runner
disables TF32 and checks every output against FP64 before and after
six paired rounds.

~~~sh
CUDA_VISIBLE_DEVICES=0 python3 -B "$work/d2.pyz" --order 20480 --seed 20261227 --output "$work/n20480-20261227.json"
~~~

The three additional tests used seed 20261227 at 10,240, 20,480 and
40,960. To check the input bytes separately on the original x86-64
NumPy build, run these commands from `matrix-multiplication/networks/`.

~~~sh
python3 -B check_cuda_replay.py --inputs-only cuda-replay
python3 -B check_masked_pairs.py --cuda-inputs masked-pairs-cuda
~~~

The `--check-plan` command reports the shared buffer sizes. Allow extra
space for the library and reference. At 40,960 the buffer pool alone
occupies about 31 GiB and the host holds a 12.5 GiB FP64 reference.
The [CUDA protocol](matrix-multiplication/cuda-trials.md) covers the
other sizes, earlier seeds and timing diagnostics. See the
[accuracy study](matrix-multiplication/networks/README.md#replay-the-grid-and-accuracy-studies-on-nvidia)
for the separate weight, basis and stress tests.

## Build the papers

Use a TeX distribution with pdfLaTeX, latexmk, Latin Modern, the
standard AMS packages, TikZ, booktabs and microtype. The sources include
the tables, proofs and circuit certificate. From the root of the checkout, run

```sh
cd manuscript
latexmk -pdf -halt-on-error -interaction=nonstopmode labels.tex
latexmk -pdf -halt-on-error -interaction=nonstopmode balanced-products.tex
latexmk -pdf -halt-on-error -interaction=nonstopmode harmonic.tex
```

## Check the inverse problems

Run from the repository root with NumPy, SymPy and SciPy installed.
The first command checks the mathematical records and the two order-three
circuits. The next two reproduce the [packing counts and costs](matrix-multiplication/networks/mask-tradeoffs.csv)
and expand the equilateral circuit exactly over $\mathbb Q(\sqrt 3)$.
The last three check the graph recovery, the scan decoder and the linear
program for the 23-product dictionary.

~~~sh
python3 -B matrix-multiplication/networks/verify.py --mode math
python3 -B matrix-multiplication/networks/mask_tradeoffs.py | cmp - matrix-multiplication/networks/mask-tradeoffs.csv
python3 -B matrix-multiplication/networks/triangle.py
python3 -B matrix-multiplication/networks/check_structure.py
python3 -B matrix-multiplication/networks/scan_inverse.py
python3 -B matrix-multiplication/networks/order_three_dictionary.py --discover
~~~

## Check the main comparisons

The short paper uses two different constructions. From the repository
root with Python 3.14.6 and NumPy 2.4.4, run the checks below without
a GPU. The integer verification of the larger tensors can take a while.

~~~sh
cd matrix-multiplication
python3 -B check_printed.py
python3 -B check_grid_paper.py
python3 -B cycle_bound.py | cmp - cycle-bound.json
python3 -B check_cycle_gpu.py | cmp - cycle-gpu/summary.csv
python3 -B -S check_wide_lift.py
python3 -B check_wide_trials.py | cmp - wide-trials/summary.csv
python3 -B check_confirmation_trials.py | cmp - confirmation-trials/summary.csv
~~~

The first three check the arithmetic argument, including the matching
appendix programs. The fourth checks the [8,192 comparison](matrix-multiplication/cycle-gpu.md).
The remaining checks cover the LITA lifts, the [wide schedule](matrix-multiplication/wide-trials.md)
and the [fresh pairs below two GiB](matrix-multiplication/confirmation-trials/summary.csv).
The timing checks audit the records. A new measurement requires Metal.

## Nine labels on the Apple M5

From the repository root with Python 3.14.6 and NumPy 2.4.4, check
the [saved runs](matrix-multiplication/nine-trials/) and
[separate profiles](matrix-multiplication/nine-profile/) without Metal.

~~~sh
cd matrix-multiplication
python3 -B check_nine_trials.py | cmp - nine-trials/summary.csv
~~~

The checker regenerates inputs, plans and shaders, checks the recorded
validation and timing data and recomputes the CSV. It cannot repeat the
floating-point checks without regenerating the GPU outputs. Ratios use
the median of within-round GPU time quotients. The profile groups
come from separate calls on seed 712309.

For new measurements use a disposable checkout on the M5 with the
macOS development tools installed. From its matrix-multiplication
directory move the saved data aside first. Existing receipts are reused.

~~~sh
mv nine-trials saved-nine-trials
mv nine-profile saved-nine-profile
python3 -B nine_trials.py
python3 -B nine_profile.py
python3 -B check_nine_trials.py
~~~

The first run at 3072 recorded elevated memory pressure. The short
paper reports the result both with and without that pair.

## Check the mathematics

Start again at the repository root. For these checks we used Python
3.14.6 with NumPy 2.4.4 and a C++ compiler. The first three scripts use the Python
standard library. Keep assertions enabled throughout.

```sh
cd matrix-multiplication
python3 -B check_printed.py
python3 -B check_pair_limit.py
python3 -B cycle_bound.py | cmp - cycle-bound.json
python3 -B omission_minimum.py
python3 -B check_beyond_six.py
python3 -B check_grid_paper.py
python3 -B beyond_six.py | cmp - beyond-six.csv
python3 -B grid_crossover.py | cmp - grid-crossover.csv
python3 -B check_direct_graph.py
python3 -B check_cuda_schedule.py
python3 -B -m unittest test_strip_cyclic
```

The first script reads the circuit printed in Appendix A and expands
all 4,096 trace coefficients. The next three check the omission argument,
the arithmetic bound and the finite enumeration. The [larger-grid checks](matrix-multiplication/beyond-six.md) validate the printed supports, projected sums and uniform crossover. The graph check compares
7,980 packed expressions at each of the two orders. The CUDA map check uses a C++ compiler to test selected tile positions on the CPU. The regression test
injects bad addresses into the strip generator.

## Audit the saved runs

In the same directory, run

```sh
python3 -B check_direct_trials.py | cmp - direct-trials/summary.csv
python3 -B check_direct_trials.py --half | cmp - half-trials/summary.csv
python3 -B check_direct_trials.py --held | cmp - half-trials/held.csv
python3 -B check_confirmation_trials.py | cmp - confirmation-trials/summary.csv
```

A successful comparison prints nothing. Each audit regenerates inputs
in panels and checks their hashes, reconstructs the dispatch plan and
Metal sources, and recomputes the paired statistics. The JSON records
include timings, error norms, hashes and memory samples. The large
output arrays used for the FP64 comparisons are temporary. A record
audit therefore cannot repeat the numerical comparison on its own.

## Run the fixed comparison on a Mac

Use Apple silicon with Metal and the Xcode command line tools. The
published timings come from an M5 with macOS 26.4.1. The device checks
in the published record audit are specific to this setup. The run
uses 1,993.25 MiB of shared buffers plus compiler, temporary files and
validation workspace. Allow several GiB of available disk space.

From the root of the checkout, choose a new output directory. The
[runner](matrix-multiplication/networks/hexagon_replay.py) leaves the
published records in place and checks both sessions. It requires the
same input, plan, shader and output hashes and timing order.

```sh
out=$(mktemp -d)
cd matrix-multiplication/networks
python3 -B hexagon_replay.py --replay "$out/original"
python3 -B hexagon_replay.py --check "$out/original" | cmp - "$out/original/summary.csv"
```

D2 and HS2 were chosen before the three confirmation inputs were
generated. The fixed comparison uses seeds 20261222, 20261223 and
20261224. Compilation and validation are outside the clocks. Warmup
and replay hashes must agree and the relative Frobenius error must
be below 0.0002. Expect times to vary even on the same machine.
