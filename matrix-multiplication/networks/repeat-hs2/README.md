# Was startup responsible for the CUDA loss at 10,240?

This is an independent repeat of the twelve cells in the [original two-method comparison](../paired-products.csv) against two-strip Strassen (HS2). The old records remain separate. Positive savings favor D2 on general inputs and the signed circuit on block masks. The statistic is the median of 100 × (1 − candidate time / HS2 time) across matched rounds. Each time column reports its own median.

[Comparison by product](summary.csv) · [Results by input](inputs.csv) · [Warm-up sensitivity](warmups.csv) · [Stage timings](stages.csv)

The [primary §18 table](../repro/runs/latest-hs2.csv) retains the six complete A6000 mask rows from this repeat. Its three dense comparisons and three M5 mask comparisons use [later full sessions](../repro/runs/README.md). Both original and repeat data below remain available for comparing runs on the same inputs.

## GPU time saved against HS2

Each cell gives the previous result followed by the repeat. GG uses two general factors. TG, TU and TT use a block tridiagonal left factor and a general, block upper triangular or block tridiagonal right factor, respectively.

| Product | Apple M5 · 10,240 | RTX A6000 · 10,240 | RTX A6000 · 20,480 |
|---|---:|---:|---:|
| GG | 9.79% → 4.15% | −5.82% → −5.99% | 9.83% → 9.85% |
| TG | 58.24% → 58.47% | 57.80% → 57.75% | 59.58% → 59.65% |
| TU | 76.11% → 76.74% | 76.06% → 75.96% | 77.19% → 77.21% |
| TT | 87.16% → 88.15% | 86.84% → 86.85% | 87.93% → 87.90% |

The block-masked circuits won all 144 GPU comparisons against HS2. All eight CUDA cells reproduced the earlier savings within 0.17 percentage points. The largest change was the M5 dense product, which went from 23/24 wins to 17/24.

## Does extra warm-up change the sign?

At order 10,240 on the RTX A6000, D2 lost all 16 rounds in each of the following sessions. Each cell under “Saved” uses the paired GPU times.

| Session | Untimed products per method per input | D2 ms | HS2 ms | Saved | Saved, rounds 3–8 only |
|---|---:|---:|---:|---:|---:|
| [Original](../d2-pairs-10240-a6000.json) | 1 | 94.02 | 88.42 | −5.82% | −5.82% |
| [Repeat](cuda-dense/d2-pairs-10240-a6000.json) | 1 | 93.35 | 87.66 | −5.99% | −5.99% |
| [Extra warm-up](cuda-warmup-10240.json) | 6 | 93.97 | 88.36 | −5.91% | −5.91% |

In the [extended run](warmup_cuda.py), the original checked warm-up was followed by five more multiplications by each method on each input. We synchronized after each. D2 saved −5.91% when it went first and −5.94% when HS2 went first. The wall-clock result was −5.90%. Excluding the first two rounds per seed preserves the balance of starting positions. The unchanged medians after this exclusion are a property of the observed order statistics.

At [20,480](cuda-dense/d2-pairs-20480-a6000.json) D2 took 564.44 ms and HS2 took 625.60 ms, with 9.85% saved and 16/16 wins. These runs give two points on opposite sides of the change in performance. They do not locate the exact crossover.

## Why the result reverses

We ran a [separate profile](stages_cuda.py) with the same Gaussian inputs, plans and round orders. We reused the compiled task lists, inserted CUDA events between launches, recorded every event once before profiling and validated both methods before and after the measured passes. The table shows median differences within matched rounds. An extra cost for D2 is positive, a saving is negative.

| Order | Prepare inputs, ms | Multiply batches, ms | Recover output, ms | Combined maps, ms | Whole product, ms |
|---:|---:|---:|---:|---:|---:|
| [10,240](stages-10240.json) | +14.85 | −17.87 | +8.50 | +23.35 | +5.49 |
| [20,480](stages-20480.json) | +57.11 | −151.64 | +32.77 | +89.88 | −61.76 |

Doubling the order multiplies the number of entries transformed by four and the number of scalar multiplications in each fixed schedule by eight. At 10,240, D2 spent more on the extra transformations than it saved on the multiplications in every measured round. The opposite held in every round at 20,480. Each column takes its median independently, so the rounded columns need not add. The profile includes instrumentation overhead. The main table uses separate runs with a single pair of events per multiplication.

## M5 variation

The [three dense input pairs](m5-dense/summary.csv) gave −3.17%, +6.69% and +6.38% on the GPU, or +4.15% pooled and 17/24 wins, down from +9.79% and 23/24. The HS2 time medians moved from 535 to 710 to 846 ms across those sessions. Seed and session order changed together. We cannot assign this variation to input values or a particular system condition. The masked runs all won 16/16. All 18 M5 warm-up output digests matched the previous records.

## What the timers include

The [dense driver](../d2_pairs_cuda.py) allocates the plan buffers and builds the kernel and library calls before generating the inputs. The [timing loop](../dense_pairs_cuda.py) computes the FP64 reference and calls both methods once on a NaN-filled output. It checks the full result and synchronizes the default stream. CUDA events then bracket one complete multiplication at a time. The wall clock includes submission and waiting for the final event. Both clocks include operations required for every call, including forming the operands and reconstructing the output. Reference calculation, initial transfers, setup, and the checked warm-up are outside the clocks.

The check after the timed rounds requires both CUDA error statistics to recur. We compared the input digests and method orders with the earlier run. Metal also records full warm-up and replay output digests. Neither experiment copies every timed answer to the host.

## Replication design

The general product uses the cyclic D2 program. The other rows use the signed circuit on ten-by-ten block masks with full diagonal blocks. HS2 sees the same arrays including every zero. The control performs dense work on those zeros. The [separate path comparisons](../masked-pairs.csv) measure the gain when the control also knows the support.

We kept the eight rounds per input and reversed the order within each pair of rounds. The M5 dense run used seeds 20261222–20261224. All other primary tests used 20261222 and 20261223. The twelve repeats comprise 200 rounds and 400 timed multiplications. Every round enters the primary estimates. All data are resident Gaussian FP32 arrays with forbidden blocks zeroed, using TF32 off on CUDA. The NVIDIA host ran dense work on card 0 and masked work on card 1. Its two cards could be active concurrently.

## Verification

From this directory with NumPy installed, run the following commands. The first four check the main comparison on the original host architecture. The final three audit the diagnostics and compare the tables with the raw records.

~~~sh
python3 -B ../hexagon_replay.py --check m5-dense
python3 -B ../hexagon_masks_metal.py --check m5-masks
python3 -B ../d2_pairs_cuda.py --check cuda-dense
python3 -B ../check_masked_pairs.py
python3 -B warmup_cuda.py --check
python3 -B stages_cuda.py --check
python3 -B check_repeat.py
~~~

Use `check_repeat.py --write` to regenerate the four CSVs. To collect new data use fresh output paths with the [same hardware procedures](../README.md#checking-and-rerunning-the-two-method-tests), selecting only `--controls hs2` for the masked CUDA trial. The two diagnostic programs each take `--plan` pointing to the extracted directory named for the matrix order and `--output` pointing to a new JSON file. Run the warm-up diagnostic at 10,240 and the stage diagnostic at 10,240 and 20,480, each separately on the same card as the dense pairs.
