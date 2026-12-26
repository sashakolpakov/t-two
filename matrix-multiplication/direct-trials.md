# A single pass through the order-20 matrix product

At order 10,240 on one Apple M5, D2 used **9.37% less GPU time** than
the four-strip standard Strassen control RS2. It won 23 of 24 paired
rounds. The median paired saving from command creation through completion
was **8.40%**. The three inputs gave GPU savings of 10.67%, 9.00% and
8.61%. At 1,280 the small integer test favored RS2 in all eight rounds.

| Method | GPU median, ms | Wall median, ms | D2 GPU saving | D2 wins | Maximum relative error |
|---|---:|---:|---:|---:|---:|
| D2, direct cyclic | 942.66 | 955.72 | — | — | 3.53 × 10⁻⁵ |
| RS2, standard Strassen | 1,027.14 | 1,041.94 | 9.37% | 23/24 | 7.29 × 10⁻⁶ |
| RG2, balanced | 1,007.72 | 1,022.01 | 7.35% | 22/24 | 5.16 × 10⁻⁶ |
| RSQ, extra register split | 1,076.72 | 1,086.78 | 12.21% | 23/24 | 1.04 × 10⁻⁵ |

The savings are medians of within-round fractions. Each clock column
reports the median of the method's own times. The maximum errors are
relative Frobenius norms against panel FP64 multiplication. The comparison
uses the same controls as the [strip experiment](strip-trials/summary.csv).
Its [full records](direct-trials/) and [paired summary](direct-trials/summary.csv)
use a new interleaved run. VM pressure samples stayed normal throughout
this experiment.

## Repeating the comparison with two methods

The later [Hexagon confirmation](confirmation-trials/summary.csv) fixed
**two** horizontal strips for Strassen, giving the faster control HS2.
D2 won 23 of 24 rounds against HS2 at 10,240 and saved 10.83% of GPU
time. In an [independent replay](networks/hexagon-replay/summary.csv)
the same pair of programs returned all six original output digests.
The count stayed at 23 of 24, with 9.79% saved on the GPU and 9.65%
from submission to completion. A separate [three-method trial](networks/live-m5.json)
with MPS had a different order design and a 0.64% median lead over HS2.
Keep the rounds of these experiments separate.

The [two-method viewer](networks/paired-products.html) also covers
tridiagonal left factors. Choose HS2 to include the value of the mask
or paths to isolate replacing groups of eight products by seven.
[Raw masked timings](networks/hexagon-masks/) ·
[Path control](networks/hexagon-paths/) ·
[All two-method results](networks/paired-products.csv)

## Which values are worth storing?

D2 uses the [cyclic LITA schedule](wide-trials.md) with ten ordinary
labels. The [six-torsor identity](cycle-eight.md) is a separate formula.
Here the two input transformations each have 487 shared values at the
boundary between the initial map and the 29 batch maps. For every ordered
pair of distinct ordinary labels there are four local values. Each of
these 360 values depends on at most seven raw blocks. Other shared
expressions can depend on hundreds. The [generator](direct_cyclic.py)
keeps the other 127 and extracts the union of the required local
expression trees separately per batch. The trees share common operations
inside the batch. The repeated work is 5,000 additional scalar gates per
position across both inputs. It leaves the order of each sum intact.

Write k = n/20 and measure storage in k × k FP32 blocks. The temporary
leaf result uses output blocks 0 through 143. The two input maps write
disjoint intervals 144 through 270 and 271 through 397. Every batch
finishes reading its inputs before the leaf and output map run. The
final reconstruction reads a separate 487-block buffer after the last
batch and can overwrite all 400 output blocks. Two further input
workspaces hold 144 blocks apiece. Including both original inputs gives
3 × 400 + 487 + 2 × 144 = 1,975 blocks, each one MiB at 10,240.

| Schedule at 10,240 | Extra scalar operations over full C2 | Scheduled map words |
|---|---:|---:|
| Four strips | 5,298,978,816 | 10,908,336,128 |
| Four quadrants | 3,875,536,896 | 9,398,255,616 |
| Direct | 1,310,720,000 | 6,029,312,000 |

Map words count source-level scalar reads and writes, including the
old value in an accumulation. Actual memory traffic depends on caching
and compilation. D2 takes 990,047,371,264 real operations versus
1,318,879,232,000 for RS2, counting both parts of each fused multiply-add.

## Checks

The [expression audit](check_direct_graph.py) assigns an integer to each
distinct expression, preserving raw addresses, signs, constants and operand
order. It substitutes the two saved input regions before comparing every
one of the 7,980 packed block expressions with the full C2 schedule. It
also compares the remaining Metal source byte for byte. This checks
source algebra independently of the numerical inputs.

The [record audit](check_direct_trials.py) regenerates plans and shaders,
checks every map offset and accumulation, regenerates the input hashes,
and checks the replay and warmup hashes against the strip records. Each
trial uses one warmup per method, then two randomized balanced cycles.
Each method occupies every position twice and each ordered pair occurs
as neighbors twice. The three Gaussian input pairs are reused across
experiments. The integer check uses one ternary input pair.

Run these commands in this directory with assertions enabled.

```sh
python3 -B check_direct_graph.py
python3 -B check_direct_trials.py | cmp - direct-trials/summary.csv
```

## Giving both methods a choice of unroll settings

In a [second comparison](half-trials/summary.csv), Strassen packed 640
of 1,280 rows at once instead of 320. Both sides could select an unroll
hint of two or four. We selected the lowest median GPU time per family
over the other two input pairs, then scored both clocks on the omitted
pair. All three folds selected two on both sides. The folds share
training runs. The pool occupied 1,993.25 MiB. VM pressure rose during
the first trial and remained normal in the other two.

| Omitted seed | D2 GPU ms | HS2 GPU ms | GPU saved | Wall saved | GPU wins |
|---:|---:|---:|---:|---:|---:|
| 187061 | 775.75 | 841.94 | 8.57% | 8.24% | 7/8 |
| 526979 | 785.77 | 854.00 | 7.45% | 6.78% | 8/8 |
| 893451 | 844.78 | 933.67 | 9.43% | 9.37% | 8/8 |
| Pooled | 785.67 | 856.65 | 8.81% | 7.50% | 23/24 |

All four fixed pairings also favored the direct schedule on each input
by median paired GPU time. The smaller 1,280 test uses five 32-row
Strassen strips because the block has five tile rows. Compare methods
within a session. Different absolute times across the two experiments
cannot establish how much the wider strip alone changed performance.

[Driver](half_trials.py) · [Raw records](half-trials/) ·
[Held-out comparisons](half-trials/held.csv)

```sh
python3 -B check_direct_trials.py --half | cmp - half-trials/summary.csv
python3 -B check_direct_trials.py --held | cmp - half-trials/held.csv
```
