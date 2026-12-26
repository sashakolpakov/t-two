"""Render the checked circuit measurements as browsable Sphinx tables."""
import csv
from functools import partial
from pathlib import Path

from docutils import nodes
from sphinx.util.docutils import SphinxDirective


CIRCUITS = [
    ("structured", 3, "upper", "13 products · tridiagonal × upper triangular, order 3"),
    ("structured", 3, "dense", "20 products · tridiagonal × dense, order 3"),
    ("structured", 4, "upper", "24 products · tridiagonal × upper triangular, order 4"),
    ("structured", 4, "dense", "36 products · tridiagonal × dense, order 4"),
    ("tetrahedron", 3, "dense", "25 products · dense tetrahedral formula, order 3"),
    ("bilr", 3, "dense", "23 products · dense signed formula, order 3"),
]


def saving(value):
    if not value:
        return "<td>—</td>"
    amount = float(value)
    style = "faster" if amount > 0 else "slower" if amount < 0 else ""
    return f'<td class="{style}">{amount:+.2f}%</td>'


def comparison(rows, method, outer, right, title, clock):
    parts = [
        f'<div class="block-scroll" tabindex="0"><table aria-label="{title}, {clock.upper()} time">',
        '<thead><tr><th>Tile</th><th>Device</th><th>ms</th><th>vs paths</th>'
        '<th>vs Strassen</th><th>vs library</th><th>Wins</th><th>Error</th></tr></thead>',
    ]
    for tile in (64, 128, 512, 1024):
        parts.append("<tbody>")
        for device in ("M5", "A6000"):
            row = rows[method, outer, right, clock, tile, device]
            parts.extend([
                f'<tr data-clock="{clock}"><td>{tile:,}</td><th scope="row">{device}</th>',
                f'<td>{float(row["median_ms"]):.3f}</td>',
                saving(row["vs_path_pct"]),
                saving(row["vs_strassen_pct"]),
                saving(row["vs_direct_pct"]),
                f'<td>{int(row["wins_all"])}/{int(row["rounds"])}</td>',
                f'<td>{float(row["max_relative_error"]):.2e}</td></tr>',
            ])
        parts.append("</tbody>")
    return "".join(parts) + "</table></div>"


class Results(SphinxDirective):
    prefix = ""

    def run(self):
        path = Path(self.env.srcdir).parent / "matrix-multiplication/networks" / self.filename
        self.env.note_dependency(str(path))
        with path.open(encoding="utf8", newline="") as f:
            rows = list(csv.DictReader(f))
        group = self.prefix + "clock"
        html = [f'<fieldset class="block-trials" data-group="{group}"><legend>Choose the clock</legend>']
        for clock, label in (("gpu", "GPU time"), ("wall", "Wall time")):
            selector = f"{self.prefix}{clock}-time"
            checked = " checked" if clock == "gpu" else ""
            html.append(f'<input type="radio" name="{group}" id="{selector}" value="{clock}"{checked}>'
                        f'<label for="{selector}">{label}</label>')
        for i, (title, render) in enumerate(self.tables(rows)):
            expanded = " open" if i == 0 else ""
            html.append(f'<details{expanded}><summary>{title}</summary>')
            for clock in ("gpu", "wall"):
                html.append(f'<div class="{clock}">{render(clock)}</div>')
            html.append("</details>")
        html.append("</fieldset>")
        return [nodes.raw("", "".join(html), format="html")]


class BlockResults(Results):
    filename = "block-comparison.csv"

    def tables(self, data):
        rows = {(r["method"], int(r["outer"]), r["right"], r["clock"],
                 int(r["tile"]), r["device"]): r for r in data
                if r["method"] in {"structured", "tetrahedron", "bilr"}}
        for method, outer, right, title in CIRCUITS:
            yield title, partial(comparison, rows, method, outer, right, title)


def masked_table(rows, control, title, clock):
    control_name = "HS2" if control == "hs2" else "Paths"
    parts = [
        f'<div class="block-scroll" tabindex="0"><table aria-label="{title}, {clock.upper()} time">',
        '<thead><tr><th>Device</th><th>Order</th><th>Right factor</th>'
        f'<th>Packed ms</th><th>{control_name} ms</th>'
        '<th>Saved</th><th>Wins</th><th>Error</th></tr></thead>',
    ]
    for device, order in (("M5", 10240), ("A6000", 10240), ("A6000", 20480)):
        parts.append("<tbody>")
        for right, label in (("general", "Dense"), ("upper", "Upper"), ("tridiagonal", "Tridiagonal")):
            row = rows[control, device, order, right]
            parts.extend([
                f'<tr data-clock="{clock}"><th scope="row">{device}</th>',
                f'<td>{order:,}</td><td>{label}</td>',
                f'<td>{float(row[clock + "_packed_ms"]):,.2f}</td>',
                f'<td>{float(row[clock + "_control_ms"]):,.2f}</td>',
                saving(row[clock + "_saved_pct"]),
                f'<td>{int(row[clock + "_wins"])}/{int(row["rounds"])}</td>',
                f'<td>{float(row["packed_error"]):.2e}</td></tr>',
            ])
        parts.append("</tbody>")
    return "".join(parts) + "</table></div>"


class HS2Results(Results):
    filename = "repro/runs/latest-hs2.csv"
    prefix = "hs2-"

    def tables(self, data):
        products = {"GG": "Dense × dense", "TG": "Tri × dense",
                    "TU": "Tri × upper", "TT": "Tri × tri"}
        devices = (("M5", 10240), ("A6000", 10240), ("A6000", 20480))
        keys = [(d, n, p) for d, n in devices for p in products]
        rows = {(r["device"], int(r["order"]), r["product"]): r for r in data}
        if len(data) != len(keys) or rows.keys() != set(keys):
            raise self.error("Expected four HS2 comparisons for each device and order")
        for (device, _, product), row in rows.items():
            rounds = 24 if device == "M5" and product == "GG" else 16
            if row["control"].lower() != "hs2" or int(row["rounds"]) != rounds:
                raise self.error("Incomplete two-method comparison against HS2")

        def render(clock):
            parts = [
                f'<div class="block-scroll" tabindex="0"><table aria-label="HS2 comparisons, {clock.upper()} time">',
                '<thead><tr><th>Device</th><th>Order</th><th>Product</th><th>Method</th>'
                '<th>Method ms</th><th>HS2 ms</th><th>Saved</th><th>Wins</th><th>Error</th></tr></thead>',
            ]
            for device, n in devices:
                parts.append("<tbody>")
                for product, label in products.items():
                    row = rows[device, n, product]
                    method = "D2" if product == "GG" else "Packed"
                    parts.extend([
                        f'<tr data-clock="{clock}"><th scope="row">{device}</th>',
                        f'<td>{n:,}</td><td>{label}</td><td>{method}</td>',
                        f'<td>{float(row[clock + "_candidate_ms"]):,.2f}</td>',
                        f'<td>{float(row[clock + "_control_ms"]):,.2f}</td>',
                        saving(row[clock + "_saved_pct"]),
                        f'<td>{int(row[clock + "_wins"])}/{int(row["rounds"])}</td>',
                        f'<td>{float(row["candidate_error"]):.3g}</td></tr>',
                    ])
                parts.append("</tbody>")
            return "".join(parts) + "</table></div>"

        yield "D2 and packed products against two-strip Strassen", render


class MaskedResults(Results):
    filename = "masked-pairs.csv"

    def tables(self, data):
        rows = {(r["control"], r["device"], int(r["order"]), r["right"]): r
                for r in data if r["seed"] == "pooled"}
        for control, title in (("masked_classical", "Original pairs · packed circuit vs admissible paths"),
                               ("hs2", "Original pairs · packed circuit vs two-strip Strassen")):
            yield title, partial(masked_table, rows, control, title)


TILED_CONTROLS = {
    "signed": "Fused Strassen, depth 8",
    "previous": "Shared projection",
    "direct": "Direct paths",
}


def tiled_table(rows, title, clock):
    parts = [
        f'<div class="block-scroll" tabindex="0"><table aria-label="{title}, {clock.upper()} time">',
        '<thead><tr><th>Control</th><th>Control ms</th><th>Tiled ms</th>'
        '<th>Median saved</th><th>Min saved</th><th>Max saved</th><th>Tiled wins</th></tr></thead>',
        '<tbody>',
    ]
    for control, label in TILED_CONTROLS.items():
        row = rows[control]
        parts.extend([
            f'<tr data-clock="{clock}"><th scope="row">{label}</th>',
            f'<td>{float(row[clock + "_control_ms"]):,.2f}</td>',
            f'<td>{float(row[clock + "_grid_ms"]):,.2f}</td>',
            saving(row[clock + "_saved_pct"]),
            saving(row[clock + "_min_pct"]),
            saving(row[clock + "_max_pct"]),
            f'<td>{int(row[clock + "_wins"])}/8</td></tr>',
        ])
    return "".join(parts) + "</tbody></table></div>"


class TiledResults(Results):
    filename = "bridge/grid/traffic/tiled-pairs.csv"
    prefix = "cycle-"

    def tables(self, data):
        rows = {row["control"]: row for row in data}
        if len(data) != len(TILED_CONTROLS) or rows.keys() != TILED_CONTROLS.keys():
            raise self.error("Expected one tiled comparison for each of the three controls")
        title = "Earlier cycle trials · two inputs, eight rounds per control"
        yield title, partial(tiled_table, rows, title)


class GridSummary(Results):
    """Pair the two independently timed controls by order on the landing page."""
    filename = "bridge/grid/leaf10/confirm.csv"
    prefix = "headline-"

    def tables(self, data):
        rows = {(int(row["n"]), row["control"]): row for row in data}
        orders = (16384, 20480, 32768)
        expected = {(n, control) for n in orders for control in ("signed", "direct")}
        if len(data) != len(expected) or rows.keys() != expected or any(
                row["rounds"] != "12" or row["seeds"] != "3" for row in data):
            raise self.error("Expected six paired comparisons with 12 rounds on three inputs each")

        def render(clock):
            parts = [
                f'<div class="block-scroll" tabindex="0"><table aria-label="Selected grids, {clock.upper()} time">',
                '<thead><tr><th>Order</th><th>Product</th><th>Strassen depth</th>'
                '<th>Saved vs Strassen</th><th>Grid time / direct time</th></tr></thead><tbody>',
            ]
            for n in orders:
                signed, direct = rows[n, "signed"], rows[n, "direct"]
                product = "Sparse cycle" if n == 32768 else "Dense"
                # The median paired ratio is one minus the median paired saving.
                ratio = 1 - float(direct[clock + "_saved_pct"]) / 100
                parts.extend([
                    f'<tr data-clock="{clock}"><th scope="row">{n:,}</th><td>{product}</td>',
                    f'<td>{int(signed["depth"])}</td>',
                    saving(signed[clock + "_saved_pct"]),
                    f'<td>{ratio:.2f}×</td></tr>',
                ])
            return "".join(parts) + "</tbody></table></div>"

        yield "RTX A6000 · three fresh inputs, 12 rounds per control", render


def confirmation_table(rows, title, clock):
    parts = [
        f'<div class="block-scroll" tabindex="0"><table aria-label="{title}, {clock.upper()} time">',
        '<thead><tr><th>Order</th><th>Control</th><th>Control ms</th><th>Grid ms</th>'
        '<th>Fewer operations</th><th>Time saved</th><th>Grid wins</th>'
        '<th>Control error</th><th>Grid error</th></tr></thead>',
        '<tbody>',
    ]
    for row in rows:
        n = int(row["n"])
        if row["control"] == "signed":
            label = f'Fused Strassen, depth {int(row["depth"])}'
        else:
            label = "Direct paths" if n == 32768 else "cuBLAS"
        parts.extend([
            f'<tr data-clock="{clock}"><th scope="row">{n:,}</th><td>{label}</td>',
            f'<td>{float(row[clock + "_control_ms"]):,.2f}</td>',
            f'<td>{float(row[clock + "_candidate_ms"]):,.2f}</td>',
            f'<td>{float(row["ops_saved_pct"]):.2f}%</td>',
            saving(row[clock + "_saved_pct"]),
            f'<td>{int(row[clock + "_wins"])}/{int(row["rounds"])}</td>',
            f'<td>{float(row["control_max_relative"]):.3g}</td>',
            f'<td>{float(row["candidate_max_relative"]):.3g}</td></tr>',
        ])
    return "".join(parts) + "</tbody></table></div>"


class ConfirmationResults(Results):
    filename = GridSummary.filename
    prefix = "confirm-"

    def tables(self, data):
        seed_file = Path(self.env.srcdir).parent / "matrix-multiplication/networks/bridge/grid/leaf10/confirm-seeds.csv"
        self.env.note_dependency(str(seed_file))
        with seed_file.open(encoding="utf8", newline="") as f:
            detail = list(csv.DictReader(f))
        if len(detail) != 18:
            raise self.error("Expected 18 per-input comparisons")
        groups = [("All three inputs · 12 rounds per order and control", data, 12)]
        for seed in ("64001", "64002", "64003"):
            groups.append((f"Seed {seed} · four rounds per control",
                           [row for row in detail if row["seed"] == seed], 4))
        for title, rows, rounds in groups:
            if [(int(row["n"]), row["control"], int(row["rounds"])) for row in rows] != [
                (n, control, rounds) for n in (16384, 20480, 32768) for control in ("signed", "direct")
            ]:
                raise self.error(f"Incomplete confirmation table for {title}")
            yield title, partial(confirmation_table, rows, title)


def setup(app):
    app.add_directive("block-results", BlockResults)
    app.add_directive("hs2-results", HS2Results)
    app.add_directive("masked-results", MaskedResults)
    app.add_directive("tiled-results", TiledResults)
    app.add_directive("grid-summary", GridSummary)
    app.add_directive("confirmation-results", ConfirmationResults)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
