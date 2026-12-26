# Sparse products with shared transforms

The [support calculation](theory.md) gives two useful tests. Count the paths and distinct output entries to bound the room for any bilinear improvement. Then look for repeated neighborhoods that admit a smaller circuit. This gives a practical choice of algorithms even when two products have the same dimensions and input density.

![Two 64 by 64 support pairs, each with four entries per input row. Paired neighborhoods pack into 128 cubes. Independent rows in this example have none.](supports.svg)

The [illustration](supports.py) counts products of tiles. Replacing eight tile products by seven also incurs additions. At scalar width one the seven-product substitution costs more arithmetic.

The [all-orders report](../orders/all-orders.html) keeps every measured block width and group count separate. The [D2 count](../orders/README.md) includes incomplete strips. The [selection audit](../bridge/README.md) separates the signed trials from the timed weighted grid. Sparse D2 is an arithmetic estimate.

## The selected grid at order 32,768

On the 16-group cycle at width 2,048, the [weighted grid](depths.md#when-both-methods-share-the-maps) saves 25.97% of operations against the least expensive common signed depth, eight. Both programs skip absent paths and share transforms. Adding groups at this fixed block width preserves the arithmetic ratio. The [degree-two criterion](theory.md#the-degree-two-criterion) distinguishes masks with identical input degrees, path counts and output multiplicities but different rank.

The [§20.20 benchmark](../bridge/grid/leaf10/confirm-32768.json) uses the tiled grid on an RTX A6000. The three seeds 64001, 64002 and 64003 change the inputs and permute the cycle after the schedules were fixed. Each comparison has four balanced rounds per seed. Timings include the complete resident FP32 product after plan construction.

| Control | Control ms | Cache-tiled grid ms | GPU time saved | Grid wins |
|---|---:|---:|---:|---:|
| Fused shared Strassen, depth eight | 529.72 | 355.58 | **32.88%** | 12/12 |
| Direct sparse paths | 49.58 | 357.08 | −618.97% | 0/12 |

These are separate timing medians. The [paired ratios](../bridge/grid/leaf10/confirm-rounds.csv) give a median grid time of 7.19 times that of direct paths. The grid matched the earlier projection's output bytes on every new input.

The earlier schedule study used seeds 20261222 and 20261223, including a tuning input. The [original grid](../bridge/grid/summary.csv) took 1,512.53 ms against 1,043.45 ms for eight shared signed levels. [Register joins](../bridge/grid/sweep.md) beat that implementation but lost against its fused version. [Shared projection](../bridge/grid/traffic/cycle-pairs.csv) saved 8.76% against the fused tree. [Tiling](../bridge/grid/traffic/tiled-pairs.csv) saved 26.00% against shared projection with identical output bytes. [Separate counter measurements](../bridge/grid/traffic/tiled-transfer.csv) recorded a drop from 297.94 to 186.47 GiB of DRAM traffic.

## Faster execution at fixed width

The separate [six-call schedule](compact/README.md) uses one signed level and integrates cyclic ordering with its maps. At width 2,048 it saved 10.61% against the original direct control and 4.74% against the faster direct control that also times its layout changes. Direct won at 2,048 when it received preordered inputs and could return the output in its preferred order. At 1,024 direct won in the original layout. The [CuPy interface](../locality/README.md#use-on-cuda) recovers a common 16-group cycle from ordered block coordinates.

## Follow-up measurements

The [crossover diagnostics](diagnostics.md) time the maps separately, test a two-level implementation and charge setup for repeated scalar CSR products with changing values. At order 65,536 with 4,096-wide blocks, two fused levels saved 23.37% of arithmetic and 12.05% of GPU time against the direct sparse control. The [depth analysis](depths.md) gives the arithmetic, storage and coefficient costs of one, two and three levels. The [offline comparison](comparison.html) shows all 14 widths. The original experiments below remain separate. The general support search is a CPU construction. The GPU tests start with specified dense blocks or fixed scalar supports.

## Sparse × sparse with dense nonzero blocks

We timed a connected cycle of blocks after independently permuting the row, shared inner and column labels. Two of the q blocks in each input row are present. Each row of the product reaches three blocks. Both programs store only the present input blocks and reachable output blocks, in sorted row order. Neither forms the full dense matrix.

* **Direct** uses one cuBLAS batched matrix multiplication per reduction pass, with a pointer for each supported path. The first pass overwrites every output block and the second accumulates the remaining contributions.
* **Shared** uses the same sparse paths. It prepares seven half-width operands per participating block once. It accumulates the seven products over inner neighbors before recovering each output block once. This is the sparse application of the signed seven-product formula in the manuscript. The algebra also covers D2 and HS2 in the [separate count](theory.md#transferring-the-dense-d2-versus-hs2-comparison).

Each stored block has side 2k. The new circuit saves qk²(8k − 35) scalar operations over direct sparse multiplication, counting all additions and products. It pays for temporary storage and extra memory traffic. In the order-65,536 case with 4,096-wide blocks, compact FP32 inputs and output occupy 7 GiB. The transformed inputs and intermediate products add 12.25 GiB, excluding indices, library workspace and the FP64 reference.

### A6000 measurements

| Order | Block side | Input density | Ops saved | Direct ms | Shared ms | GPU time saved | Wins |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 512 | 12.50% | 12.30% | 0.889 | 1.363 | −53.34% | 0/16 |
| 32,768 | 2,048 | 12.50% | 12.45% | 52.603 | 55.107 | −4.62% | 0/16 |
| 65,536 | 4,096 | 12.50% | 12.47% | 431.648 | 410.006 | +5.31% | 16/16 |
| 65,536 | 2,048 | 6.25% | 12.45% | 105.846 | 111.021 | −4.62% | 0/16 |
| 65,536 | 512 | 1.56% | 12.30% | 6.865 | 10.627 | −54.84% | 0/16 |
| 98,304 | 4,096 | 8.33% | 12.47% | 656.341 | 617.512 | +5.78% | 16/16 |

[Paired summary](summary.csv) · [Card 0 size sweep](bsr-a6000.json) · [Sparser cycle](sparser-q24.json) · [Card 1 with 32 groups](fixed-n-q32.json) · [Card 1 with 128 groups](fixed-n-q128.json)

The first three rows keep the graph size and density fixed. The runs at the same order of 65,536 change local block width and density together. The smaller widths at this order used a second A6000. These tests bracket a crossover for this implementation. They give no universal block threshold.

Each cell uses two FP32 Gaussian inputs with seeds 20261222 and 20261223, two warm-ups per method and eight matched rounds per seed. We reverse the method order within consecutive pairs. Time saved is the median of 100 × (1 − shared/direct) within rounds. The time columns are individual medians. GPU events and synchronized wall times include both linear maps and all numerical work. Both methods reuse a fixed support. Symbolic discovery, pointer construction, allocation, compilation, transfers and validation are outside the timed interval. Each product runs on one card. The two cards could be active concurrently.

Across all six configurations, the largest relative Frobenius errors were 1.15 × 10⁻⁶ for direct and 1.63 × 10⁻⁶ for shared, rounded up. TF32 was disabled. The code checks every entry of every reachable output block against FP64 before and after timing and requires the two error statistics to recur. The [checker](check_sparse.py) independently enumerates the coordinate paths and verifies the signed tensor coefficients. The direct implementation is one support-aware baseline. These trials do not compare against every sparse library algorithm or account for changing supports on each call.

## Irregular scalar CSR

CUDA supports sparse multiplication. We ran [CuPy CSR × CSR](csr_control.py) on the second A6000 with six distinct positions sampled uniformly per row in each matrix of order 8,192. This experiment creates the sparse output anew inside each timed call. We verified support and all values independently with FP64 path sums.

| Seed | Paths | Reachable outputs | Eligible cubes | Median GPU time | Output count bound on removable products | Exact removable products |
|---:|---:|---:|---:|---:|---:|---:|
| 81411 | 294,912 | 294,389 | 0 | 0.449 ms | 0.1774% | 0 |
| 81413 | 294,912 | 294,372 | 0 | 0.475 ms | 0.1832% | 0 |

Each reachable output is an independent bilinear form because different outputs use disjoint coordinate monomials. The number of reachable outputs is therefore a lower bound on the number of products in any exact bilinear formula with these supports. The [proof](theory.md#a-limit-on-every-exact-bilinear-algorithm-for-the-random-scalar-model) extends to growing dimension. A [stronger support certificate](theory.md#a-sharper-obstruction-for-the-two-measured-scalar-supports) proves that both exact bilinear ranks are 294,912. Neither mask permits any scalar product savings in this model. The CSR timings are a baseline on different inputs and a different storage format. No speedup over cuSPARSE is claimed.

## Run the checks

From this directory, use Python 3.11 or later with assertions enabled. The first check uses the standard library and reads the dense plans from the existing archive in the parent directory. The last two checks need NumPy to reconstruct the scalar masks.

~~~sh
python3 -B -S check_sparse.py
python3 -B csr_control.py --check
python3 -B rank_certificate.py
~~~

To collect new results, copy the two standalone programs to the GPU host or run locally with NumPy and CuPy. Use an idle device and new output names. The largest configuration requires at least 43.875 GiB free on one GPU including validation and headroom. For a small test use only the first command with the extra option `--widths 256`.

~~~sh
CUDA_VISIBLE_DEVICES=0 python3 -B bsr_cuda.py --output cycle.json
CUDA_VISIBLE_DEVICES=0 python3 -B bsr_cuda.py --q 24 --widths 2048 --output large.json
CUDA_VISIBLE_DEVICES=1 python3 -B bsr_cuda.py --q 32 --widths 1024 --output medium.json
CUDA_VISIBLE_DEVICES=1 python3 -B bsr_cuda.py --q 128 --widths 256 --output small.json
CUDA_VISIBLE_DEVICES=1 python3 -B csr_control.py --output scalar.json
~~~

Use the available card number on a single-device host. These commands cover the original sparse controls. To check the §20.20 paper benchmark, run the following from the directory containing [t-two-repro.pyz](../t-two-repro.pyz) with fresh output directories. The offline command writes `tables/selected/confirm.csv`. The second runs the two cycle comparisons on [CUDA](../repro/README.md#confirm-both-baselines-on-fresh-inputs). For the earlier stage and counter study use the [two-seed procedure](../bridge/grid/traffic/README.md#run-the-cache-tiling-checks).

~~~sh
python3 -B -S t-two-repro.pyz verify --output tables
python3 -B t-two-repro.pyz cuda --suite confirm --orders 32768 --output fresh
~~~
