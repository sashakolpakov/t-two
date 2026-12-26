# Two comparisons of the 2,048-square W16 grid on Apple M5

The [fused kernel](shuffle.metal) assembles both operands once and
multiplies them with SIMD shuffles. Two 4 × 4 products fit in a
32-lane group. The last half group reads only its own active lanes.
The 321 slabs now require 642 fewer dispatches and can omit two
temporary arrays totalling 13,041,280 bytes. All 31,969,861 points,
signed addresses, FP32 scales and the entire transposed recovery
match the [original plan](w16.json).

| Control | Control GPU ms | Fused GPU ms | Paired fused/control | Fused wins | Wall ratio |
|---|---:|---:|---:|---:|---:|
| [Direct MPS](shuffle.json) | 4.825 | 95.061 | 19.726× | 0/8 | 18.923× |
| [Original W16](pair-shuffle.json) | 156.964 | 97.436 | 0.610× | 8/8 | 0.611× |

The second experiment isolates fusion. It saved **39.00% of GPU time**
and 38.91% of wall time at the same 5,915,133,392 abstract operations.
Direct MPS remained much faster. The time columns use separate medians
within each experiment. Ratios and savings use medians of within-round
ratios across the two seeds. The [two-row summary](shuffle.csv) calls
the fused method `weighted` and the earlier implementation `original`.

Each experiment uses the [same timing and validation protocol](README.md),
with fresh samples and a shared buffer pool sized to the larger program.
Both seeds gave matching input hashes, full result hashes and FP64 error
statistics across W16 implementations. The largest relative error was
4.047 × 10⁻⁶. The MPS result also matched its earlier replay on each seed.

## Reproduce

Run the first command to check both records and compare them with the
earlier W16 run using only the standard library. The second regenerates
plans, tables and inputs with NumPy 2.4.4 on macOS. The remaining commands
collect and check fresh timings on M5.

~~~sh
python3 -B -S audit_shuffle.py
python3 -B audit_shuffle.py --rebuild
python3 -B measure_shuffle.py --output fresh-direct.json
python3 -B pair_shuffle.py --output fresh-pair.json
python3 -B audit_shuffle.py --direct fresh-direct.json --pair fresh-pair.json --write fresh.csv
~~~
