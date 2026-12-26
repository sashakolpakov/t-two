import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

project = "t-two"
author = "Alexander Kolpakov"
extensions = ["sphinx.ext.mathjax", "blocks"]
html_theme = "furo"
html_title = "t-two · Matrix multiplication"
html_static_path = ["_static"]
html_css_files = ["reading.css"]
html_theme_options = {
    "light_css_variables": {"color-brand-primary": "#105567", "color-brand-content": "#116073"},
    "dark_css_variables": {"color-brand-primary": "#87daca", "color-brand-content": "#87daca"},
}
exclude_patterns = ["_build"]
highlight_language = "none"
