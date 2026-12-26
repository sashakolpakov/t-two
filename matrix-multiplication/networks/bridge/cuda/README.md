# Does sharing the signed maps save time?

The [CUDA runner](measure.py) compares the same one-level signed formula
with and without reuse on the [permuted block cycle](../../sparse/README.md).
The comparison with direct multiplication answers a separate question.
Even when reuse helps, direct multiplication can still win.

For each cycle, 16 groups of stored blocks give 32 blocks in A, 32 in B
and 48 in C. There are 64 supported paths. Both signed schedules
compute **448 half-width matrix products** in the same order. Only the
placement of the linear maps and the associated accumulation change.

| Method | Input preparation | First and second cuBLAS batches | Output |
| --- | --- | --- | --- |
| Direct | None | 48 and 16 full blocks | Accumulate into 48 output blocks |
| Independent | Seven forms on each input of each of 64 paths | 336 and 112 half-width products, both overwriting | Recover each path, then add the two contributions where needed |
| Shared | Seven forms on each of 32 distinct blocks per input | 336 half-width products, then 112 accumulated into their corresponding gates | Recover once at each of 48 destinations |

The independent kernel decodes both contributions at a shared destination
in registers, so it needs no intermediate full-width copy. The shared
method accumulates the second batch with cuBLAS `beta=1`. Both methods
use the same [signed expressions](schedule.py) and allocate scratch once
outside the timed calls. They can round differently in FP32. Their
comparison includes the consequences of reuse for storage, traffic and
accumulation order. It does not measure support discovery.

The dense case has one block in each array and one path. Sharing has no
effect there, so we compare one direct CuPy matrix multiplication with
the signed split only. The matrix order is the stored block width $L$ for
dense cases and $16L$ for cycles. All inputs and outputs are resident,
with no dense expansion of a sparse product.

## How to run

From this directory in a checkout, use Python 3.11 or newer. The CPU
check requires NumPy. It passes actual pointer tables from the CUDA
launcher to a NumPy simulator, checks the seven ordered forms against
the signed tensor, and compares every entry with a separate dense FP64
product for small integer and Gaussian inputs. It supplies no GPU
timings. The second command also checks the local M5 input streams,
pairings, counts and summary schema. Reproducing input digests can
depend on the host architecture and NumPy version.

~~~sh
python3 -B test_numpy.py
python3 -B test_numpy.py --metal ../metal/m5.json
~~~

For measurements use an idle NVIDIA device with CuPy, cuBLAS and NumPy.
Each destination below must be a new directory. The default run covers
dense widths 512, 1,024, 2,048, 4,096 and 8,192 and cycle widths 512 and
1,024. The last command runs the wider cycle alone. To include it in the
first run, pass `--cycle 512 1024 2048` to that command.

~~~sh
export CUDA_VISIBLE_DEVICES=0
python3 -B measure.py --output fresh
python3 -B -S audit.py fresh
python3 -B audit.py fresh --inputs
python3 -B measure.py --output fresh-wide --dense --cycle 2048
~~~

A short hardware check can use `--dense 512 --cycle 512`. The runner
checks free memory before each trial. Its largest default requirement is
7.5625 GiB. The 2,048 cycle requires up to 10.6875 GiB. These checks
include space for validation and library use. They are estimates of
required headroom, separate from the algorithm's counted scratch space.

Each run produces `raw.json` and `summary.csv`. The [audit](audit.py)
uses the standard library to regenerate the schedules and CSV, check
hashes, replay errors, round counts and orders, and verify operation
counts. The optional `--inputs` check needs NumPy on the measuring host.
The CPU simulator and offline audit cannot validate CUDA compilation
or replace a hardware run.

## What a round measures

Each cycle uses three separate pairs, shared versus direct, shared
versus independent, and independent versus direct. Pair order reverses
on the second seed. Seeds 20261222 and 20261223 each generate one NumPy
FP32 standard-normal array for A followed by one for B in sorted block
order. The [M5 experiment](../metal/measure.py) uses the same generator
and logical paths. CUDA batches across paths within each pass. Metal
submits one batch per path. Compare timings within each device.

Every method gets two untimed warmups. Its first call overwrites
NaN-filled storage and checks every active result against the FP64
path sum. A separate replay must match the error values and output
digest. Relative Frobenius error must stay below $3\times10^{-5}$.
TF32 is disabled. Each seed gives four pairs of consecutive rounds,
reversing method order within each pair.

CUDA events cover all numerical work, including input maps and result
recovery. Wall times also include submission and synchronization. Neither
clock charges compilation, planning, allocation, input transfers, pointer
tables or validation. The reported percentage is the median of
$100(1-t_{candidate}/t_{control})$ within matched rounds. The time
columns display separate medians. Positive savings favor the candidate.

## Arithmetic and storage

For $L=2k$ let $a,b$ count active input blocks, $T$ paths and $D$ output
blocks. Counting each multiplication, addition and subtraction once gives

| Method | Scalar operations | Extra FP32 entries |
| --- | ---: | ---: |
| Direct | $(2TL-D)L^2$ | 0 |
| Independent | $(14Tk+15T-4D)k^2$ | $21Tk^2$ |
| Shared | $(14Tk+5(a+b)+D)k^2$ | $7(a+b+D)k^2$ |

Both signed methods perform $7Tk^3$ scalar multiplications. Sharing
removes $5(3T-a-b-D)k^2$ additions. At width 1,024 on the cycle this
saves 0.08705% of the independent arithmetic and reduces the FP32
scratch from 1,344 MiB to 784 MiB. The actual paired run reuses a single
buffer sized for the larger schedule. Per-method workspace in the CSV
excludes the common inputs and output, validation, library storage and
small index tables. See the [arithmetic derivation](../../sparse/depths.md).
