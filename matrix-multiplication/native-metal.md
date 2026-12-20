# Native Metal comparison on Apple M5

The two-level LITA-32 paired leaves have a [separate matched experiment](matched.md) using compensated arithmetic for both versions. The results here use a different arithmetic pipeline.

**The eight-point interpolation saved products and increased median elapsed time in all six small batches.** At large sizes the curve projection recovers a known three-real-product formula. It improved elapsed time against four products. The time comparison with Gauss 3M varied across shapes. The [error theorem](product-errors.md) gives a dimension-independent mathematical distinction between those two three-product formulas.

## Test protocol

All methods take the same resident, contiguous complex64 input pair and produce an interleaved complex64 output. A [native Objective-C++ runner](native_runner.mm) encodes each complete method into one command buffer and waits for completion before starting another. The time is the GPU end timestamp minus the GPU start timestamp. It includes every packing, arithmetic and reconstruction dispatch. Setup, memory allocation, compilation, CPU reference checks, command encoding and host waits lie outside this interval. Python generates the shaders and the inputs before invoking the native binary.

Each method runs three warmups. The first starts with NaNs in the output. We check every resulting element against a CPU complex128 product of the same inputs, with a relative Frobenius error limit of $2\times10^{-4}$. The accuracy check covers one seeded random pair or batch per shape. Balanced rounds give each method each position equally often and balance adjacent method pairs within rounds. Reported times are medians in milliseconds. Wins compare timings within the same round. They help distinguish a consistent difference from a difference between close medians. [Driver](metal_compare.py) · [Raw samples, stage lists, shader and input hashes, order and errors](native-metal.json)

## Single large complex GEMM

Every variant below uses float32 MPSMatrixMultiplication without opting into reduced precision. All use one batched call per method. We use the narrow projection dimensions from [DeepBench](https://github.com/baidu-research/DeepBench/blob/master/code/kernels/gemm_problems.h) as shape examples with complex data. The shapes are $M\times K$ times $K\times N$.

- **Four** packs $XU,YV,XV,YU$ in four planes. The two duplicated input planes are charged to this implementation.
- **Projected four** packs $YV,W_+,W_-,XU$ and recovers the real part directly. **Projected three** drops $XU$ and reconstructs it from the three remaining values. This pair isolates the effect of the orbit identity. It uses the symmetric three-product formula of [Dai and Lim](https://arxiv.org/pdf/2207.08769#page=14).
- **Gauss** packs $XU,YV,(X+Y)(U+V)$, the same number of real products as projected three.
- **LITA-16 and LITA-32** apply one published bilinear level to whole complex tiles. Each outer term uses three real tile products, either Gauss or projected. Both use [the same six surrounding transform kernels](lita_tiles.py), with the change of real coordinates fused into the input and output stages. The scalar shared-correction circuit in [the count proof](retained-advantage.md) is a separate algorithm that requires commuting leaves. Its 4,096 count has no measured timing here.

| M × K × N | Four | Projected four | Gauss | Projected three | Projected three wins vs projected four | Wins vs Gauss |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 × 1,024 × 1,024 | 4.286 | 4.054 | 3.145 | 2.996 | 16/16 | 8/16 |
| 2,048 × 2,048 × 128 | 3.632 | 3.316 | 2.603 | 2.734 | 16/16 | 5/16 |
| 2,048 × 2,048 × 2,048 | 48.777 | 51.392 | 36.504 | 37.901 | 15/16 | 9/16 |
| 4,096 × 4,096 × 128 | 22.117 | 20.832 | 16.659 | 16.017 | 16/16 | 11/16 |
| 4,096 × 4,096 × 4,096 | 521.100 | 515.355 | 391.269 | 388.445 | 12/12 | 7/12 |

These are matched runs with LITA times in the same rounds below. The two relative errors here refer to standalone 3M products in the first table. On these five inputs, projected three had about 18% lower relative error than Gauss.

| M × K × N | LITA-16 Gauss | LITA-16 projected | LITA-32 Gauss | LITA-32 projected | Gauss error | Projected error |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 × 1,024 × 1,024 | 10.071 | 9.920 | 14.623 | 14.780 | 8.12e-07 | 6.65e-07 |
| 2,048 × 2,048 × 128 | 18.764 | 18.651 | 27.362 | 28.326 | 1.15e-06 | 9.38e-07 |
| 2,048 × 2,048 × 2,048 | 71.087 | 71.690 | 81.038 | 82.457 | 1.15e-06 | 9.38e-07 |
| 4,096 × 4,096 × 128 | 100.541 | 103.980 | 129.717 | 128.396 | 1.62e-06 | 1.32e-06 |
| 4,096 × 4,096 × 4,096 | 419.621 | 413.502 | — | — | 1.62e-06 | 1.33e-06 |

In the main run, the 4,096 square was restricted to LITA-16 to keep GPU allocations below 7 GiB. At 4,096 an observed 388.445 ms versus 391.269 ms and seven wins in twelve rounds give little evidence for a speed advantage over Gauss. The largest relative error among the tiled outputs was $1.94\times10^{-4}$. All results passed the stated threshold in this run.

### 4,096 square with both LITA bases

A separate run used 8.83 GiB of GPU buffers and 16 balanced rounds with the same inputs. These times belong together. Absolute latency changed considerably between runs and the order of the two fastest methods reversed. [Full repeat with accuracy flags](full-4096.json)

| Implementation | Median ms | Relative Frobenius error | Below $2\times10^{-4}$ |
|---|---:|---:|---|
| Four | 348.557 | 1.146e-6 | Yes |
| Projected four | 354.659 | 1.239e-6 | Yes |
| Gauss | 258.347 | 1.621e-6 | Yes |
| Projected three | 259.719 | 1.325e-6 | Yes |
| LITA-16 Gauss | 352.351 | 6.023e-5 | Yes |
| LITA-16 projected | 352.790 | 4.966e-5 | Yes |
| LITA-32 Gauss | 362.460 | 2.696e-4 | **No** |
| LITA-32 projected | 346.835 | 2.241e-4 | **No** |

Projected three won eight rounds against Gauss and all sixteen against projected four. The two LITA-32 results are diagnostics only. The driver saved the measurements and exited with failure for the two accuracy violations. The projected formula reduced the observed error relative to Gauss at both LITA bases. Neither this observation nor the signed-error theorem guarantees the same behavior on other inputs.

## Small independent products

The direct, orbit on/off and single-dispatch LITA columns each use one Metal dispatch. Both orbit modes and single-dispatch LITA use one 256-thread group per matrix pair. At size 32 the orbit kernel fuses all seven Strassen subproducts into that group. The direct kernel uses one group per 16-square output tile. The remaining LITA variants use six or seven dispatches within the same command buffer. All time columns are milliseconds for the entire batch.

| Size | Batch | Direct | Orbit off | Orbit on | Single LITA | Factored LITA | Packed LITA | On wins vs off |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 256 | 0.032 | 0.232 | 0.248 | 0.955 | 1.070 | 1.052 | 2/36 |
| 16 | 2,048 | 0.107 | 0.736 | 0.792 | 2.974 | 3.747 | 2.945 | 4/36 |
| 16 | 8,192 | 0.545 | 2.366 | 2.452 | 9.075 | 24.250 | 15.336 | 8/36 |
| 32 | 64 | 0.032 | 0.247 | 0.278 | 0.785 | 1.246 | 1.591 | 0/36 |
| 32 | 512 | 0.146 | 1.062 | 1.212 | 3.154 | 3.855 | 3.513 | 3/36 |
| 32 | 1,024 | 0.275 | 1.992 | 2.216 | 6.250 | 9.295 | 7.224 | 2/36 |

The interpolation step itself costs time here. Direct Metal was fastest. These are implementations in this repository, with published LITA coefficients. No claim is made about the fastest possible kernel for a given formula. [Orbit kernel](orbit_kernel.py) · [Single-dispatch LITA](lita_single.py) · [Factored and packed LITA](lita_factored.py) · [Published generator](https://github.com/khoruzhii/lita/blob/1486ce42b393f689f509ecd79717f8bc98a9d57b/scripts/lita.py)

| Size | Orbit off products | Orbit on products | LITA products |
|---:|---:|---:|---:|
| 16 | 2,208 | 2,196 | 2,228 |
| 32 | 15,456 | 15,372 | 14,180 |

The product columns count input-dependent complex multiplications for one pair. A smaller product count can require more additions, barriers or data movement. The orbit formulas include products mixing both matrices in one factor, which require commuting entries. The large tiled LITA tests instead use the bilinear formulas on entire matrices of reals.
