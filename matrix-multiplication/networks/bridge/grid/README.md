# Reproduce the paper's weighted carriers

[Selection audit](../README.md) · [Paper, §§20.12–20.21](../../../../manuscript/harmonic.pdf#page=71) · [CUDA at width 2,048](summary.csv) · [M5 at width 2,048](m5/summary.csv) · [Dense CUDA at 10,240](selected-10240.csv)

[Primary results](leaf10/confirm.csv) · [By input](leaf10/confirm-seeds.csv) · [All 72 rounds](leaf10/confirm-rounds.csv) · [Protocol](leaf10/confirmation.md)

## The paper benchmark for §§20.20–20.21

The selected grid won all 12 rounds against fused Strassen at each order. The signed controls use the depth minimizing arithmetic on the same support. Direct multiplication won its own 12 rounds at every order.

| Product | Signed depth | GPU saving against fused tree | Grid time / direct time |
|---|---:|---:|---:|
| Dense 16,384 | 11 | **60.88%** | 5.12× |
| Dense 20,480 | 11 | **57.27%** | 4.30× |
| Cycle 32,768 | 8 | **32.88%** | 7.19× |

The [dense implementation](leaf10/README.md) groups prefixes and keeps the first projection on chip. The [cycle implementation](traffic/README.md#cache-tiling-on-the-same-cycle) groups consumers of common input tiles. Both were fixed before measurement on seeds 64001, 64002 and 64003. Separate grid timings against each control include the full resident product after setup. The [24-round package replay](../../repro/runs/README.md#sparse-confirmation-over-ssh) repeats the sparse case on the same inputs and is excluded here.

The earlier two-seed studies explain changes in execution. At 10,240, fusing the signed tree's last split reversed the original timing advantage. At width 2,048, register joins beat the original signed implementation on both supports and lost to its fused version. On the cycle, [shared projection](traffic/README.md#shared-projection-on-the-cycle) saved 8.76% against fused depth eight.

[Order sweep](sweep.md) · [20 initial CUDA sweep pairs](sweep.csv) · [Two M5 pairs](m5/shuffle.md) · [Three shared projection pairs](traffic/cycle-pairs.csv) · [Three cache tiling pairs](traffic/tiled-pairs.csv) · [Logical data references](access.csv) · [Measured DRAM and L2 traffic](traffic/README.md)

## From the proof to the run

1. For a dense product of order 10,240, [selected.py](selected.py) calls [weighted_bound.finite](../../weighted_bound.py). The cheapest allowed bill uses the whole side, no binary prefix, digit length 32 and classical leaves of side 5. The proof fixes weight parameter 5 for this even digit length. The control is the depth-ten signed tree with leaves of side 10. It attains the paper's reference H(10,240).
2. At block width 2,048 the [shared bound](../../sparse/shared_bound.py) uses the number of participating input and output blocks divided by the number of paths. The dense ratio is 3 and the 16-group cycle ratio is 7/4. Both select digit length 16, leaf 4. The map bill permits several weights. We fix parameter 3 using the grid choices in §16's binary comparison and [the cycle pricing code](../../sparse/weighted_cycle.py). The proof now states the convention explicitly. Eight signed levels minimize arithmetic for both graphs.
3. Both implementations use the eight ordered rows, odd-parity signs, digit passes, projected partial sums and routed powers of the weights from §§14–16. The signed coefficient on each point is applied through the transposed test map. Input maps run once per participating block. Contributions to an output at a given point are summed before recovery.

| Selected circuit | Gates per path | Left map | Right map | Recovery | Weighted operations | Signed operations |
|---|---:|---:|---:|---:|---:|---:|
| One block, width 2,048 | 31,969,861 | 37,839,563 | 38,193,927 | 69,873,320 | 5,915,133,392 | 7,722,726,720 |
| Cycle, width 2,048 | 31,969,861 | 37,839,563 | 38,193,927 | 69,873,320 | 329,936,104,704 | 445,687,890,944 |
| Dense 10,240 | 1,517,767,301 | 1,679,068,043 | 1,684,024,327 | 3,197,354,280 | 505,508,808,975 | 705,558,976,900 |

Map counts are per leaf position. They include nonunit scales and lost pair reuse. Each classical dot of length u costs 2u−1, counting a multiply-add as two operations. Signs, addresses and copies are free. The cycle has 32 left blocks, 32 right blocks, 64 paths and 48 outputs. A different arrangement of the same number of multiplications need not give the same carrier. The [rejected prefix](excluded/README.md) illustrates the distinction.

## Original schedules against the stated control

All rows represent eight paired rounds. Positive percentages favor the weighted grid. Time columns show GPU milliseconds.

| Device and product | Control | Control ms | Grid ms | Paired time saved | Wins |
|---|---|---:|---:|---:|---:|
| A6000 dense 10,240 | Signed depth 10 | 2,092.11 | 1,573.46 | **24.79%** | 8/8 |
| A6000 dense 2,048 | Signed depth 8 | 23.51 | 38.08 | −61.70% | 0/8 |
| A6000 cycle 32,768 | Signed depth 8 | 1,043.45 | 1,512.53 | −44.96% | 0/8 |
| A6000 dense 2,048 | Direct | 0.91 | 38.09 | −4,087.08% | 0/8 |
| A6000 cycle 32,768 | Direct paths | 52.08 | 1,515.36 | −2,803.91% | 0/8 |
| M5 dense 2,048 | Direct MPS | 6.15 | 162.94 | −2,564.36% | 0/8 |

At 10,240 the selected grid also saved 24.81% of wall time. Its largest relative Frobenius error was 5.43 × 10⁻⁶, rounded up, against 7.72 × 10⁻⁵ for ten signed levels. The host plan took 173.0 seconds and reached about 15 GiB of process memory during preparation. The result applies to repeated calls with the plan already built. The [earlier A6000 study](../../../../manuscript/harmonic.pdf#page=63) measured 88.55 ms for three-level HS2 on card 0. The arithmetic-minimizing tree is a much slower implementation at this order.

## The three cache tiling comparisons

This earlier two-seed study at 32,768 included a tuning input. The [tiled grid](traffic/locality.py) keeps the selected 64 paths, 4 × 4 leaves and all 48 output blocks. It groups input rows with common sources, batches nearby prefixes and computes private recovery values at their only use. All 201,326,592 FP32 entries matched the preceding grid on each seed. The table below is the historical comparison used for the stage and counter analysis.

| Control | Control ms | Tiled ms | Paired GPU time saved | Tiled wins |
|---|---:|---:|---:|---:|
| Fused shared Strassen, depth eight | 529.73 | 356.62 | 32.69% | 8/8 |
| Same weighted circuit, shared projection | 482.77 | 357.43 | 26.00% | 8/8 |
| Direct sparse paths | 50.99 | 357.95 | −604.74% | 0/8 |

Each [pair](traffic/tiled-pairs.csv) has its own rounds. The first compares the selected circuits, the second isolates the combined scheduling changes and the third measures performance against direct evaluation on the same support. [Separate profiles](traffic/tiled-transfer.csv) show a 37.41% drop in DRAM traffic between the grids, from 297.94 to 186.47 GiB, despite only 1.73% fewer logical FP32 references. The [reproduction notes](traffic/README.md#cache-tiling-on-the-same-cycle) include stage times, memory requirements and counter checks.

## How the schedules preserve the products

In the original width-2,048 implementation, [stream.py](stream.py) partitions the live points into 321 nonempty pieces by their first two digits. Neither omitted coordinate of a test projection is among these first two. Both projections can therefore be reduced completely before freeing a piece. The kernels issue each active point product once. The cycle's three full transformed arrays would take 213.42 GiB. The streamed workspace, including indices, is 28.71 GiB. A write and a read of each joined input and summed output account for at least 426.84 GiB of logical accesses per cycle call. This is an implementation count. Cache hits and repeated reads affect actual device traffic.

At 10,240 [dense.py](dense.py) holds 87,149,634 projected tiles per slot. A warp joins inputs in registers and uses shuffles to evaluate a 5 × 5 product. The two output projections read the same product slab. A table indexed by the first four digits' exceptional or ordinary classes handles the 2,948,384,968 signed output incidences. Array offsets use wide arithmetic because there are 2,178,740,850 FP32 entries per projected bank. The weighted workspace uses 33.30 GiB. The full dense and sparse points are streamed without padding, rank truncation or a carrier fallback.

## Timings and validation

All trials use resident FP32 inputs, with two warm-ups per method including validation and four paired rounds per seed. Consecutive rounds reverse order. The primary results use 12 rounds per comparison on seeds 64001–64003. The earlier experiments above used eight on 20261222 and 20261223. All numerical transforms, products and recovery are timed. Planning, compilation, allocations, transfers and validation are excluded. The JSON files retain setup costs separately. The full output is checked against FP64 and the result digest must repeat. CUDA disables TF32. Savings are medians of paired values of 100(1−candidate/control). Each time column is a separate median. The same seeds can give different input bytes across hosts. Every within-device comparison shares the exact arrays.

For costs C and times T, the effective rate is C/T. The candidate saves time if its rate relative to the control exceeds its cost ratio. The audit reports that threshold beside the cost ratio divided by the median paired time ratio. This is a diagnostic of the observed times, with no prediction for an unmeasured order. In the original schedules at width 2,048 the grid needed 76.59% of the signed rate for one block and 74.03% for the cycle. It attained 47.37% and 51.07%, respectively. At 10,240 the threshold was 71.65% and the grid attained 95.27%.

## Check the records

Run in this directory with Python 3.11 or later. Commands using `-S` need only the standard library. The numerical checks require NumPy. The signed code test uses the standard library and a C++ compiler. Use the generating host and NumPy build for exact input stream regeneration.

~~~sh
python3 -B -S leaf10/confirmation.py
python3 -B -S replay.py
python3 -B -S test_selection.py
python3 -B -S m5/audit_w16.py
python3 -B -S m5/audit_shuffle.py
python3 -B -S sweep.py
python3 -B -S stages.py
python3 -B -S access.py
python3 -B -S traffic/calibrate.py
python3 -B -S traffic/check_cycle.py
python3 -B -S traffic/tiled_check.py
python3 -B traffic/test_locality.py
python3 -B traffic/test_w16_projection.py
python3 -B traffic/test_wires.py
python3 -B -S m5/traffic/probe.py
python3 -B test_stream.py
python3 -B test_dense.py
python3 -B test_signed.py
python3 -B m5/audit_w16.py --rebuild
~~~

The small-grid checks reconstruct each slot independently from the ordered rows and digit columns. The full-size check enumerates prefix types and both projected incidence counts. Source pins bind measured plans to their generators. The checks verify schedules, costs, error bounds, replay hashes, both clocks and the summary CSV files. The files tiny.json and mini.json are short hardware checks at other widths and do not enter the evidence table.

## Fresh local or remote runs

The [portable archive](../selected-grids.pyz) is also bundled in [t-two-repro.pyz](../../t-two-repro.pyz). From the combined package directory, run `python3 -B t-two-repro.pyz cuda --suite confirm --output fresh` for the paper benchmark. Choose a single order with `--orders 16384`, `--orders 20480` or `--orders 32768`. See the [local and SSH guide](../../repro/README.md#confirm-both-baselines-on-fresh-inputs). The commands below run the earlier schedules from the checkout.

Use fresh directories. The CUDA trials used an RTX A6000 with 48 GiB, NumPy 2.4.4, CuPy 14.3.0 and CUDA runtime 12.9. Allow space for the original inputs, answer, reference, signed workspaces, CUDA context and library buffers beyond the weighted workspace. The 10,240 host plan can take several minutes. An insufficient-memory error stops the run. The original cards were 0 for dense and 1 for the cycle. A single GPU can run all cases sequentially.

~~~sh
python3 -B replay.py --run single --card 0 --output fresh-single
python3 -B replay.py --run cycle --card 0 --output fresh-cycle
python3 -B replay.py --run dense --card 0 --output fresh-dense
~~~

For SSH, use a checkout at the same revision in the host's t-two directory with the CUDA Python environment active. From this local directory, for example,

~~~sh
host=user@host
dir=t-two/matrix-multiplication/networks/bridge/grid
ssh "$host" "cd $dir && python3 -B replay.py --run dense --card 0 --output fresh-dense"
scp "$host:$dir/fresh-dense/selected-10240.json" ./fresh-dense.json
python3 -B -S dense.py --check fresh-dense.json
~~~

For a single block or cycle, use the corresponding run name and a fresh destination, retrieve its two JSON files, then run `python3 -B -S audit_grid.py fresh-cycle/main-*.json`. On the generating host add `--inputs` to that audit or use `python3 -B replay.py --inputs` for the archived CUDA trials.

On Apple M5 use NumPy and the macOS developer tools. [The Metal runner](m5/measure_w16.py) serializes the same 321 pieces into a native command buffer. The reference here is direct MPS. No M5 sparse weighted measurement is claimed.

~~~sh
python3 -B m5/measure_w16.py --output fresh-m5.json
~~~
