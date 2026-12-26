# Fusing dense point products with their first projection

[Paper, §20.21](../../../../../manuscript/harmonic.pdf#page=79) ·
[Primary results](confirm.csv) · [By input](confirm-seeds.csv) ·
[All 72 paper rounds](confirm-rounds.csv) · [All orders](../../../orders/all-orders.html)

## Dense benchmark in §20.21

The grouped kernels used fixed schedules on seeds 64001, 64002 and 64003. Each dense order accounts for 24 of the paper's 72 paired rounds. The remaining 24 cover the sparse cycle in §20.20. See the [common protocol](confirmation.md) for execution order, FP64 checks, costs, memory and local or SSH replay.

| Order | Control | Control ms | Grid ms | GPU saved | Wall saved | Grid wins |
|---:|---|---:|---:|---:|---:|---:|
| 16,384 | Fused depth 11 | 4,716.26 | 1,844.58 | **60.88%** | 60.84% | 12/12 |
| 16,384 | cuBLAS | 360.12 | 1,843.19 | −412.19% | −408.51% | 0/12 |
| 20,480 | Fused depth 11 | 7,659.33 | 3,272.81 | **57.27%** | 57.26% | 12/12 |
| 20,480 | cuBLAS | 759.46 | 3,268.38 | −330.28% | −329.97% | 0/12 |

Times are medians of complete resident GPU calls after setup. Savings use the paired ratios within each row. The grid beat the arithmetic-minimizing tree at both orders. It took 5.12 and 4.30 times as long as direct cuBLAS. [16,384 record](confirm-16384.json) · [20,480 record](confirm-20480.json)

## Earlier two-seed experiments

The following measurements use 20261222 and 20261223, including the tuning seed. The [paired results](prefix.csv), [instrumented stages](prefix-stages.csv), [16,384 record](prefix-16384.json) and [20,480 record](prefix-20480.json) show the effects of fusion and grouping independently of the primary results.

## Where the time went

In the [original sweep](../sweep.md) the arithmetic savings over the
fused depth-eleven tree changed by less than a percentage point between
16,384 and 20,480. GPU savings fell from 20.20% to 7.99%. The first
two columns below isolate the cost of producing the small products and
reducing them to the two output projections. Each row reports median
CUDA event times in milliseconds for two instrumented calls on the first
seed. These calls are separate from the paired measurements.

| Order | Products | Projection | Original combined | Fused | Fused and grouped |
|---|---:|---:|---:|---:|---:|
| 16,384 | 2499.63 | 701.53 | 3201.16 | 1612.40 | 1276.36 |
| 20,480 | 5028.96 | 1101.43 | 6130.39 | 2641.86 | 2330.43 |

The point kernel grew by a factor of 2.01 while the rest of the
original program grew by 1.60. In the smaller leaf all 64
accumulator positions were useful. The 10 × 10 leaf filled 100 of 128
positions, and the old kernel loaded five adjacent columns per row.
The old schedule also wrote every product to a global buffer and read
it separately along two projection axes. The [original hardware
counters](../traffic/observations.csv) measured 2.60 and 4.49 TB of
DRAM transfers for the grid. The fused Strassen control moved 3.17
and 5.21 TB. These are whole-call volumes, with one TB equal to
10¹² bytes.

## The same weighted circuit

The [selector](../higher_audit.py) chooses one uncut grid with digit
length 32, weight parameter 5 and leaf side 8 or 10. It fixes the
routed maps and 1,517,767,301 live points. The reference minimizes
the signed arithmetic count at depth 11. Both sides use the same
programs for their outer maps as in the first sweep.

1. [Fuse the dot products and both projections](fusion.py). A CUDA
   block owns a four-digit prefix. Each of its 17 warps processes
   two columns of the remaining 34 × 34 square. A thread loads
   contiguous pairs. Each live product is evaluated once. The first
   multiply rounds to FP32 and the later multiply-adds are fused
   in the original order. Accumulate the signed columns in registers
   and store four or six rows in shared memory for the ordered row
   sums. The signed incidence lists are tested for every one of the
   256 prefix types. No reduction changes its term order.
2. [Group prefixes](prefix_tiles.py). Within each first-digit band,
   sort the three remaining prefix digits into cubes of side eight.
   Each of three projected operands omits one digit. On a full cube
   at fixed suffix, each operand therefore has at most 64 distinct
   addresses across 512 prefixes. Move both output address tables
   with the prefix metadata. The other inputs, arithmetic, band order
   and recovery segments stay fixed.

For leaf side *u*, the eliminated global references total
4 × *u*² × (1,517,767,301 stores + 2,948,384,968 reads) bytes.
This removes 1.143 TB at 16,384 and 1.786 TB at 20,480, **36.92%**
of the logical FP32 traffic at each order. The new program keeps the
old arena for the stage comparison. Its reserved workspace stays
26.87 and 37.84 GiB. These byte savings are source counts. The stage
timings measure the net effect of fusion, vector loads and the changed
launch geometry together. The last column isolates the additional
effect of grouping. No new DRAM counters enter these estimates.

## Earlier complete resident products

| Order | Fewer operations | Fused Strassen ms | Updated grid ms | GPU saved | Wall saved | GPU wins |
|---|---:|---:|---:|---:|---:|---:|
| 16,384 | 29.33% | 4716.14 | 1856.57 | 60.64% | 60.62% | 8/8 |
| 20,480 | 28.36% | 7657.03 | 3268.07 | 57.32% | 57.32% | 8/8 |

[Paired execution](paired.py) uses the same fused Strassen source,
FP32 inputs, arithmetic depths, plan hashes and execution orders as
the first sweep. TF32 is off. An RTX A6000 ran each order, card 1
at 16,384 and card 0 at 20,480. The two jobs could overlap across
cards. The first seed, 20261222, was used for tuning. It and 20261223
each contribute four order-balanced rounds after warm-up. Times
include all maps from resident input through ordinary output. Setup,
reference products, profiling and checks are excluded. Displayed times
are separate medians. Savings are medians of within-round percentages.

Both methods reproduced every output digest from the original sweep
before and after timing. Each output was also compared with the full
FP64 reference. The old and new percentage estimates come from separate
sessions. The control minimizes arithmetic among the specified trees.
These results do not establish an advantage against direct cuBLAS.

## Check and reproduce

For the [72-round benchmark](confirmation.md#replay), use `cuda --suite confirm` with the combined package. The commands below check the earlier two-seed experiments only.

From this directory, the first command needs only Python 3.11 or later.
The second uses NumPy. The remaining commands run from the networks
directory. Use a 48 GiB CUDA GPU, NumPy, CuPy and a fresh output
directory. See [hardware and SSH instructions](../../../repro/README.md).

~~~sh
python3 -B -S check.py
python3 -B test_prefix.py
cd ../../..
python3 -B t-two-repro.pyz cuda --suite prefix --orders 20480 --output large
python3 -B -S bridge/grid/leaf10/check.py --check large --orders 20480
~~~

Omit the order filter on both commands to run and verify both sizes.
The [offline verifier](check.py) checks the source and plan hashes,
timing order, both clocks, errors, stage sets and CSVs. Each of the
three diagnostic schedules must reproduce the full weighted output
on the tuning seed. Each paired method must match the original
output for both seeds.
