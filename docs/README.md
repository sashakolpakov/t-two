# Sphinx documentation

[Read online](https://sashakolpakov.github.io/t-two/) · [Primer](primer.rst) · [Graph recovery and accuracy](networks.rst) · [M5 and CUDA experiments](experiments.rst) · [Verification](verification.rst) · [Reference chapters](reference/)

Build from the repository root with Python 3.14.

~~~sh
python3 -m venv docs/_build/venv
source docs/_build/venv/bin/activate
python -m pip install -r docs/requirements.txt
python -m sphinx -n -W -b html docs docs/_build/html
python docs/check.py
python -m http.server --bind 127.0.0.1 --directory docs/_build/html 8000
~~~

Open [the local site](http://127.0.0.1:8000/) or jump to the
[72 paired rounds in Sections 20.20–20.21](http://127.0.0.1:8000/experiments.html#fresh-grid),
the [Section 18 comparisons with HS2](http://127.0.0.1:8000/experiments.html#latest-hs2),
the [earlier cycle diagnostics](http://127.0.0.1:8000/experiments.html#tiled-cycle),
the [original mask and path comparisons](http://127.0.0.1:8000/experiments.html#hexagon-masks)
or the [original block sweep](http://127.0.0.1:8000/networks.html#block-results).
The tables use native HTML controls. MathJax loads from a CDN.

The [experiment guide](../REPRODUCING.md) distinguishes CPU audits of the
saved timings from new hardware runs. The site build includes the three PDF
manuscripts, both executable archives, their checksums and the timing
and counter records. The site check compares the downloads with the
source files and counts the GPU and wall-time rows. It also checks
that the main series has four distinct rounds for each order, control
and seed. The separate SSH replay uses the same three sparse inputs.

For the [current paper](../manuscript/harmonic.tex) and the
reproduction packages follow the [build order](contributing.rst).
Edit the guides directly. For the numbered reference, edit
[balanced-products.tex](../manuscript/balanced-products.tex),
rebuild the PDF and run `python docs/generate.py` with Pandoc 3.10 installed.
Commit the regenerated pages with the manuscript. See [maintenance](contributing.rst).
