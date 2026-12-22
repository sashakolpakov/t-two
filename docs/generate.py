"""Export the reference from the same TeX as the PDF. Requires Pandoc 3.10."""
from hashlib import sha256
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
TEX = HERE.parent / "manuscript" / "balanced-products.tex"
OUT = HERE / "reference"
CHAPTERS = """
operations translations orbit envelope replacement propagation cycle prices
metal pairs omissions registers lift batches basis digits storage comparisons
conclusions circuit
""".split()


def convert(tex):
    return subprocess.run(
        ["pandoc", "-f", "latex", "-t", "rst", "--wrap=none",
         "--lua-filter", str(HERE / "normalize.lua")],
        input=tex, text=True, check=True, stdout=subprocess.PIPE
    ).stdout


def write(name, body):
    text = "\n".join(line.rstrip() for line in body.strip().splitlines())
    (OUT / (name + ".rst")).write_text(
        ".. Generated from manuscript/balanced-products.tex by docs/generate.py\n\n"
        + text + "\n", encoding="utf-8")


def generate():
    OUT.mkdir(exist_ok=True)
    tex = TEX.read_text(encoding="utf-8")
    tex = re.sub(r"\\cmidrule\(lr\)\{.*?\}", "", tex)
    tex, bib = tex.split(r"\begin{thebibliography}{99}")
    entries, appendix = bib.split(r"\end{thebibliography}")
    refs = re.findall(r"\\bibitem\{(.*?)\}(.*?)(?=\\bibitem|\Z)", entries, re.S)
    citations = {}
    bibliography = "Literature and formula sources\n==============================\n"
    for i, (key, item) in enumerate(refs, 1):
        # Inline math cannot be nested inside an RST link or emphasis.
        item = item.replace(r"$4\times4$", "4 × 4").replace(
            r"$\langle4,4,4:48\rangle$", "⟨4,4,4:48⟩")
        bibliography += f"\n.. _bib-{key}:\n\n**[{i}]** {convert(item).strip()}\n"
        citations[key] = f":ref:\x60[{i}] <bib-{key}>\x60"
    write("literature", bibliography)

    def cite(match):
        links = " ".join(citations[k] for k in match[2].split(","))
        return links + (", " + match[1].replace("~", " ") if match[1] else "")

    text = convert(tex + appendix).replace("{align*}", "{aligned}")
    text = re.sub(r":raw-latex:\x60\\cite(?:\[(.*?)\])?\{(.*?)\}\x60", cite, text)
    text = re.sub(r"\x60([\d.]+) <#([^>]+)>\x60__",
                  lambda m: f":ref:\x60{'A' if m[2]=='cert' else m[1]} <{m[2]}>\x60", text)
    # Keep explicit targets with their headings when splitting into pages.
    pattern = r"(?m)^(?:\.\. _[-\w]+:\n\n)?([^\n]+)\n={3,}\n"
    heads = list(re.finditer(pattern, text))
    if len(heads) != len(CHAPTERS) or ":raw-latex:" in text:
        raise ValueError("Check section list and unconverted LaTeX")
    for i, (name, h) in enumerate(zip(CHAPTERS, heads)):
        end = heads[i+1].start() if i+1 < len(heads) else len(text)
        title = ("A" if name == "circuit" else str(i+1)) + ". " + h[1]
        body = text[h.end():end]
        body = re.sub(r"(?m)^(.+:ref:.+)\n\^{4,}$", lambda m: m[1]+"\n"+"^"*len(m[1]), body)
        write(name, text[h.start():h.start(1)] + title + "\n" + "="*len(title) + "\n" + body)
    (OUT / "source.sha256").write_text(sha256(TEX.read_bytes()).hexdigest() + "\n")


if __name__ == "__main__":
    generate()
