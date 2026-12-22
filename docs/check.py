"""Check local links and compare rendered reference coverage with the TeX."""
from collections import Counter
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlparse

DOCS = Path(__file__).resolve().parent
HTML = DOCS / "_build" / "html"


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = set()
        self.links = []
        self.counts = Counter()
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        data = dict(attrs)
        if "id" in data:
            self.ids.add(data["id"])
        for name in ("href", "src"):
            if data.get(name):
                self.links.append(data[name])
        if tag in ("table", "pre"):
            self.counts[tag] += 1
        for name in data.get("class", "").split():
            if name in ("theorem", "lemma", "proof"):
                self.counts[name] += 1


def check():
    pages = {p: Page(p) for p in HTML.rglob("*.html")}
    if HTML / "index.html" not in pages:
        raise SystemExit("Build the HTML site before checking it.")
    counts = Counter()
    for path, page in pages.items():
        for link in page.links:
            url = urlparse(link)
            if url.scheme or url.netloc:
                continue
            dest = (path.parent / unquote(url.path)).resolve() if url.path else path
            if not dest.exists() or (url.fragment and dest in pages
                                     and unquote(url.fragment) not in pages[dest].ids):
                raise SystemExit(f"Broken link in {path.name} to {link}")
        if path.parent == HTML / "reference":
            counts.update(page.counts)
            for role in (":raw-latex:", ":math:", ":ref:"):
                if role in path.read_text(encoding="utf-8"):
                    raise SystemExit(f"Unrendered {role} in {path.name}")

    source = DOCS.parent / "manuscript/balanced-products.tex"
    if sha256(source.read_bytes()).hexdigest() != (DOCS / "reference/source.sha256").read_text().strip():
        raise SystemExit("Reference changed. Run python docs/generate.py and commit the output.")
    tex = source.read_text(encoding="utf-8")
    for tag, env in (("theorem", "theorem"), ("lemma", "lemma"), ("proof", "proof"),
                     ("pre", "verbatim"), ("table", "tabular")):
        expected = tex.count(r"\begin{" + env + "}")
        if counts[tag] != expected:
            raise SystemExit(f"{tag}: rendered {counts[tag]}, expected {expected}")
    print(f"Checked local links in {len(pages)} pages and reference coverage.")


if __name__ == "__main__":
    check()
