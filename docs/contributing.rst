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
   python -m http.server --bind 127.0.0.1 --directory docs/_build/html 8000

Open ``http://127.0.0.1:8000/``. Search is built locally. Equations
load MathJax from a CDN, so use the linked PDFs for offline reading.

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
``docs/`` directly. The two data tables are read from the published
CSV files during the Sphinx build.

After changing the evidence, rerun the relevant checks in
:doc:`verification` before updating claims. Keep the main README
focused on the principal results. Put exploratory comparisons and
their provenance in ``RESEARCH.md``.
