"""Check site links, paper and data downloads, and reference coverage."""
from collections import Counter
import csv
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
        self.group = None
        self.selectors = Counter()
        self.labels = Counter()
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
        if tag == "fieldset":
            self.group = data.get("data-group")
        if tag == "input" and data.get("type") == "radio" and self.group:
            self.selectors[self.group, data.get("name"), data.get("id"),
                           data.get("value"), "checked" in data] += 1
        if tag == "label" and self.group:
            self.labels[self.group, data.get("for")] += 1
        if tag == "tr" and "data-clock" in data:
            self.counts[self.group, data["data-clock"]] += 1
        for name in data.get("class", "").split():
            if name in ("theorem", "lemma", "proof"):
                self.counts[name] += 1

    def handle_endtag(self, tag):
        if tag == "fieldset":
            self.group = None


def check():
    pages = {p: Page(p) for p in HTML.rglob("*.html")}
    if HTML / "index.html" not in pages:
        raise SystemExit("Build the HTML site before checking it.")
    counts = Counter()
    downloads = set()
    for path, page in pages.items():
        for link in page.links:
            url = urlparse(link)
            if url.scheme or url.netloc:
                continue
            dest = (path.parent / unquote(url.path)).resolve() if url.path else path
            if dest.parent.parent == HTML / "_downloads":
                downloads.add(dest)
            if not dest.exists() or (url.fragment and dest in pages
                                     and unquote(url.fragment) not in pages[dest].ids):
                raise SystemExit(f"Broken link in {path.name} to {link}")
        if path.parent == HTML / "reference":
            counts.update(page.counts)
            for role in (":raw-latex:", ":math:", ":ref:"):
                if role in path.read_text(encoding="utf-8"):
                    raise SystemExit(f"Unrendered {role} in {path.name}")

    directory = DOCS.parent / "matrix-multiplication/networks"
    table = directory / "block-comparison.csv"
    masks = directory / "masked-pairs.csv"
    with table.open(encoding="utf-8", newline="") as f:
        circuits = Counter(row["clock"] for row in csv.DictReader(f) if row["vs_direct_pct"])
    with masks.open(encoding="utf-8", newline="") as f:
        pairs = sum(row["seed"] == "pooled" for row in csv.DictReader(f))
    tiled = directory / "bridge/grid/traffic/tiled-pairs.csv"
    with tiled.open(encoding="utf-8", newline="") as f:
        controls = Counter(row["control"] for row in csv.DictReader(f))
    if controls != {"signed": 1, "previous": 1, "direct": 1}:
        raise SystemExit("Expected three distinct cache-tiled controls")

    rounds = directory / "bridge/grid/leaf10/confirm-rounds.csv"
    with rounds.open(encoding="utf-8", newline="") as f:
        trials = Counter((int(r["n"]), r["control"], int(r["seed"]), int(r["round"]))
                         for r in csv.DictReader(f))
    orders = (16384, 20480, 32768)
    if trials != Counter((n, control, seed, i) for n in orders
                         for control in ("signed", "direct")
                         for seed in (64001, 64002, 64003) for i in range(1, 5)):
        raise SystemExit("Expected 72 distinct rounds, four per order, control and seed")

    tables = (
        ("index.html", "headline-", {"gpu": len(orders), "wall": len(orders)}),
        ("networks.html", "", circuits),
        ("experiments.html", "hs2-", {"gpu": 12, "wall": 12}),
        ("experiments.html", "", {"gpu": pairs, "wall": pairs}),
        ("experiments.html", "cycle-", {"gpu": len(controls), "wall": len(controls)}),
        ("experiments.html", "confirm-", {"gpu": 24, "wall": 24}),
    )
    for name, prefix, rows in tables:
        page = pages[HTML / name]
        group = prefix + "clock"
        for clock in ("gpu", "wall"):
            selector = f"{prefix}{clock}-time"
            if (page.selectors[group, group, selector, clock, clock == "gpu"] != 1
                    or page.labels[group, selector] != 1
                    or page.counts[group, clock] != rows[clock]):
                raise SystemExit(f"Missing or invalid {selector} selector or circuit rows in {name}")

    papers = [DOCS.parent / "manuscript" / name for name in
              ("harmonic.pdf", "labels.pdf", "balanced-products.pdf")]
    reports = [directory / name for name in (
        "weighted-bound.json", "hexagon-bounds.csv", "paired-products.html",
        "paired-products.csv", "cuda-crossover.html", "cuda-accuracy.html", "orders/all-orders.html",
        "t-two-repro.pyz", "t-two-repro.pyz.sha256",
        "bridge/selected-grids.pyz", "bridge/selected-grids.pyz.sha256",
        "bridge/grid/leaf10/confirm.csv", "bridge/grid/leaf10/confirm-seeds.csv",
        "bridge/grid/leaf10/confirm-rounds.csv", "bridge/grid/leaf10/confirm-16384.json",
        "bridge/grid/leaf10/confirm-20480.json", "bridge/grid/leaf10/confirm-32768.json",
        "bridge/grid/leaf10/prefix.csv", "bridge/grid/leaf10/prefix-stages.csv",
        "bridge/grid/leaf10/prefix-16384.json", "bridge/grid/leaf10/prefix-20480.json",
        "bridge/grid/traffic/tiled-stages.csv", "bridge/grid/traffic/tiled-transfer.csv",
        "bridge/grid/traffic/tiled-counters.json", "bridge/grid/traffic/tiled-events.json",
        "repro/runs/latest-hs2.csv", "repro/runs/confirm-ssh/confirm.csv",
        "repro/runs/tiled/tiled-events.json", "repro/runs/tiled/tables/tiled-pairs.csv",
    )]
    for source in [table, masks, tiled, *reports, *papers, directory / "repro/counts.csv",
                   directory / "repro/runs/package.csv"]:
        copies = (dest for dest in downloads if dest.name == source.name)
        if not any(p.read_bytes() == source.read_bytes() for p in copies):
            raise SystemExit(f"Stale or missing download for {source.name}")

    source = DOCS.parent / "manuscript/balanced-products.tex"
    if sha256(source.read_bytes()).hexdigest() != (DOCS / "reference/source.sha256").read_text().strip():
        raise SystemExit("Reference changed. Run python docs/generate.py and commit the output.")
    tex = source.read_text(encoding="utf-8")
    for tag, env in (("theorem", "theorem"), ("lemma", "lemma"), ("proof", "proof"),
                     ("pre", "verbatim"), ("table", "tabular")):
        expected = tex.count(r"\begin{" + env + "}")
        if counts[tag] != expected:
            raise SystemExit(f"{tag}: rendered {counts[tag]}, expected {expected}")
    total = sum(sum(rows.values()) for _, _, rows in tables)
    print(f"Checked links in {len(pages)} pages, {total} circuit rows, {len(trials)} paired rounds, "
          "downloads and reference coverage.")


if __name__ == "__main__":
    check()
