# t-two

**A Tensor–Torsor Approach to Matrix Multiplication**

This repository studies dense matrix multiplication using tensor decompositions and cyclic
translations. It includes proofs, executable checks, Metal kernels and raw timings.

[Paper · 20 pages](manuscript/labels.pdf) · [Technical reference · 53 pages](manuscript/balanced-products.pdf) · [Documentation](https://sashakolpakov.github.io/t-two/) · [Reproduce the results](REPRODUCING.md)

## Main results

| Question | Result |
| --- | --- |
| How much arithmetic can we save? | At least **24.17%** for every integer order from 8,192 against the [specified standard Strassen trees](matrix-multiplication/strassen-bound.md), with independent stopping depths. |
| Does that construction run faster? | At 8,192 the six-torsor program beat Strassen down to side eight by **27.95%**. It took **6.03×** as long as [three levels with library leaves](matrix-multiplication/cycle-gpu.md). |
| Can we keep large products and stay below 2 GiB of shared buffers? | At 10,240 a [cyclic schedule for the LITA tensor](matrix-multiplication/direct-trials.md) beat two-strip Strassen in **23 of 24 rounds**, saving **10.83%** of GPU time and **10.59%** of wall time. |

The last comparison used resident FP32 matrices on one Apple M5 and three fresh
input pairs. Savings are medians of within-round ratios. The largest relative
Frobenius errors were 3.53 × 10⁻⁵ for the cyclic schedule and 7.29 × 10⁻⁶ for
Strassen. [Inspect the per-input results](matrix-multiplication/confirmation-trials/summary.csv).

On two [NVIDIA RTX A6000s](matrix-multiplication/cuda-trials.md), the CUDA port with cuBLAS leaves took 5.6–5.8% longer than two-strip Strassen at 10,240. With more memory it saved **9.90–10.05% at 20,480**. At 30,720 it saved 15.41–15.90% against two-strip Strassen. At 40,960 on one card it saved **19.47% against two-strip Strassen and 35.05% against direct cuBLAS**.

The [Gram products note](gram/README.md) explores a separate question. Which symmetries can a 17-product scheme for $AA^T$ have?

## Check the arithmetic

From the repository root, run these checks with Python 3.14. They use the
standard library and require no GPU.

~~~sh
cd matrix-multiplication
python3 -B check_printed.py
python3 -B cycle_bound.py | cmp - cycle-bound.json
~~~

The first command verifies the printed order-four circuit. The second
recomputes the finite part of the bound. A successful comparison is silent.

[Build the Sphinx docs locally](docs/). For the complete experiment history, alternative formulas and earlier
benchmarks, see the [research archive](RESEARCH.md).
