# Reproducing the paper

Start with [A Tensor–Torsor Approach to Matrix Multiplication](manuscript/labels.pdf).
In the [technical reference](manuscript/balanced-products.pdf),
Section 7 gives the six-torsor product, Section 11 counts the surviving
terms and Section 17 describes the one-pass GPU experiment. The paper
and the saved measurements can be checked without a GPU.

## Build the paper

Use a TeX distribution with pdfLaTeX, latexmk, Latin Modern and the
standard AMS packages. The source includes the tables, proofs and
circuit certificate. From the root of the checkout, run

```sh
cd manuscript
latexmk -pdf -halt-on-error -interaction=nonstopmode labels.tex
latexmk -pdf -halt-on-error -interaction=nonstopmode balanced-products.tex
```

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
3.14.6 with NumPy 2.4.4. The first three scripts use the Python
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
python3 -B -m unittest test_strip_cyclic
```

The first script reads the circuit printed in Appendix A and expands
all 4,096 trace coefficients. The next three check the omission argument,
the arithmetic bound and the finite enumeration. The [larger-grid checks](matrix-multiplication/beyond-six.md) validate the printed supports, projected sums and uniform crossover. The graph check compares
7,980 packed expressions at each of the two orders. The regression test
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

Run in a disposable checkout so that the archived JSON records stay
intact. The runner validates and skips any seed whose record is
already present. These commands use a new output directory in the
disposable copy.

```sh
work=$(mktemp -d)
git clone https://github.com/sashakolpakov/t-two.git "$work/t-two"
cd "$work/t-two/matrix-multiplication"
mv confirmation-trials published-confirmation
python3 -B confirmation_trials.py
python3 -B check_confirmation_trials.py
```

D2 and HS2 were chosen before the three confirmation inputs were
generated. The fixed comparison uses seeds 20261222, 20261223 and
20261224. Compilation and validation are outside the clocks. Warmup
and replay hashes must agree and the relative Frobenius error must
be below 0.0002. Expect times to vary even on the same machine.

## CUDA comparisons in the principal paper

From `matrix-multiplication/`, run `python3 -B check_cuda_trials.py`
and `python3 -B check_cuda_scaling.py` to verify the exported sources
and summarize the timings. These checks use the saved records and
require no GPU. The [CUDA protocol](matrix-multiplication/cuda-trials.md)
describes the two RTX A6000s, the stage diagnostics, the FP64 checks
and the commands for rerunning the experiments.
