Build and maintain the documentation
=====================================

Build from the root of a clone. The reference pages are checked in so
that reading and building the documentation do not require a TeX
installation, a GPU or Pandoc. Use Python 3.14.

.. code-block:: bash

   python3 -m venv docs/_build/venv
   source docs/_build/venv/bin/activate
   python -m pip install -r docs/requirements.txt
   python -m sphinx -n -W -b html docs docs/_build/html
   python docs/check.py
   python -m http.server --bind 127.0.0.1 --directory docs/_build/html 8000

Open ``http://127.0.0.1:8000/``. Search is built locally. Equations
load MathJax from a CDN, so use the linked PDFs for offline reading.

Update the current paper and packages
-------------------------------------

The current article is ``manuscript/harmonic.tex``. Keep the matching
PDF with it. After changing a runner or its archived records, build the
selected-grid archive first. The main package embeds that exact file.
Run these commands from the repository root, then rebuild the site with
``-E`` and run ``python docs/check.py`` to check the linked downloads.

.. code-block:: bash

   (cd manuscript && latexmk -pdf -halt-on-error harmonic.tex)
   cd matrix-multiplication/networks
   python3 -B -S bridge/bundle.py --write
   python3 -B -S bridge/test_package.py
   python3 -B repro/build.py --force
   python3 -B repro/build.py --check
   shasum -a 256 -c t-two-repro.pyz.sha256
   (cd bridge && shasum -a 256 -c selected-grids.pyz.sha256)
   cd ../..

The ``tiled-results`` directive reads the earlier two-input trials in
``bridge/grid/traffic/tiled-pairs.csv`` from the networks directory.
Run ``python3 -B -S bridge/grid/traffic/tiled_check.py`` there to check
both clocks, stage times, output digests and the fit on the held-out
order. Keep those data separate from the paper's three-input series.

Update the reference
--------------------

Edit ``manuscript/balanced-products.tex`` for changes to the numbered
chapters. Rebuild its PDF, then regenerate the web chapters from the
repository root with Pandoc 3.10.

.. code-block:: bash

   (cd manuscript && latexmk -pdf -halt-on-error balanced-products.tex)
   python docs/generate.py
   python -m sphinx -E -n -W -b html docs docs/_build/html
   python docs/check.py
   git diff -- docs/reference

The generator handles section boundaries, theorem containers, citations
and cross-references. If the manuscript gains a section, update
``CHAPTERS`` in ``docs/generate.py`` and its entry in ``docs/index.rst``.
Generated chapters belong in ``docs/reference/``. Edit the guides in
``docs/`` directly. Update :doc:`networks` when ``manuscript/harmonic.tex``
changes. Keep :doc:`experiments` and :doc:`verification` in step with the
drivers and the saved records. The Sphinx build reads the original
confirmation and nine-coordinate tables from CSV files.

The ``masked-results`` and ``block-results`` directives in
``docs/blocks.py`` read ``masked-pairs.csv`` and ``block-comparison.csv``
from ``matrix-multiplication/networks/`` at build time. The controls use
standard HTML and CSS, so readers can compare both clocks without
JavaScript. Run ``python -B check_masked_pairs.py`` and
``python -B check_blocks.py`` from that directory to check the tables
against the raw timing records.

The landing page's ``grid-summary`` and the experiment guide's
``confirmation-results`` use ``networks/bridge/grid/leaf10/confirm.csv``.
The guide adds ``confirm-seeds.csv`` for the per-input tables. Keep the
24 rounds in ``networks/repro/runs/confirm-ssh/`` separate from the 72
main rounds. The ``hs2-results`` directive reads the twelve complete
comparisons from ``networks/repro/runs/latest-hs2.csv``. The documentation
workflow verifies both packages and checks the timing report before
publishing. Run the same checks from ``matrix-multiplication/networks/``.

.. code-block:: bash

   python3 -B -S bridge/bundle.py
   python3 -B -S bridge/test_package.py
   python3 -B -S repro/test_release.py
   python3 -B -S orders/report.py

After changing the evidence, rerun the relevant checks in
:doc:`verification` before updating claims. Keep the main README
focused on the principal results. Put exploratory comparisons and
their provenance in ``RESEARCH.md``.
