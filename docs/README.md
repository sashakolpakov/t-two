# Sphinx documentation

[Read online](https://sashakolpakov.github.io/t-two/) · [Primer](primer.rst) · [Verification](verification.rst) · [Reference chapters](reference/)

Build from the repository root with Python 3.14.

~~~sh
python3 -m venv docs/_build/venv
source docs/_build/venv/bin/activate
python -m pip install -r docs/requirements.txt
python -m sphinx -n -W -b html docs docs/_build/html
python docs/check.py
python -m http.server --bind 127.0.0.1 --directory docs/_build/html 8000
~~~

Open [the local site](http://127.0.0.1:8000/). MathJax loads from a CDN.

Edit the guides directly. For the numbered reference, edit the TeX manuscript,
rebuild the PDF and run `python docs/generate.py` with Pandoc 3.10 installed.
Commit the regenerated pages with the manuscript. See [maintenance](contributing.rst).
