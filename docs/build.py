"""Build an offline guide from the public Markdown, examples and archived results."""

import base64
import csv
import html
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

from bs4 import BeautifulSoup
from latex2mathml.converter import convert
from readme_renderer.markdown import render

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "dist/docs"
PAGES = {
    "README.md": ("start", "Quick start"),
    "docs/recipes.md": ("recipes", "Recipes"),
    "docs/reference.md": ("api", "Estimator API"),
    "docs/algorithms.md": ("math", "How it works"),
    "docs/migration.md": ("upgrade", "Migration"),
    "docs/plugins.md": ("plugins", "Plugins"),
    "experiments/v2/README.md": ("results", "Benchmarks"),
    "experiments/v2/AUTOML.md": ("compare", "Compare models"),
    "experiments/v2/PROTOCOL.md": ("protocol", "Validation protocol"),
    "experiments/README.md": ("archive", "Earlier experiments"),
    "CONTRIBUTING.md": ("develop", "Contributing"),
    "CHANGELOG.md": ("history", "Release history"),
    "LICENSE.md": ("license", "License"),
}
SYSTEMS = {
    "AutoGluon_benchmark": "AutoGluon",
    "H2OAutoML": "H2O AutoML",
    "autosklearn": "auto-sklearn",
    "flaml": "FLAML",
}


def source(path):
    return (ROOT / path).read_text(encoding="utf-8")


def comparison():
    """Require the complete four-system panel for both budgets."""
    tasks = {}
    with (ROOT / "experiments/v2/results/automl.csv").open(encoding="utf-8") as file:
        for r in csv.DictReader(file):
            if r["framework"] not in SYSTEMS:
                continue
            name = r["name"]
            method = SYSTEMS[r["framework"]]
            task = tasks.setdefault(name, {"metric": r["metric"], "id": r["task"]})
            for col in ("standalone", "pipeline"):
                value = float(r[col])
                if task.setdefault(col, value) != value:
                    raise ValueError(f"Inconsistent {col} scores for {name}")
            panel = task.setdefault(r["constraint"].split("8c")[0], {})
            if method in panel:
                raise ValueError(f"Duplicate {name} score for {method}")
            panel[method] = {
                "score": float(r["reference"]),
                "standalone": int(r["standalone_folds_won"]),
                "pipeline": int(r["pipeline_folds_won"]),
            }
    expected = {row[2] for row in json.loads(source("experiments/v2/tasks.json"))[12:]}
    for budget in ("1h", "4h"):
        if tasks.keys() != expected or any(
            t[budget].keys() != set(SYSTEMS.values()) for t in tasks.values()
        ):
            raise ValueError("Incomplete AutoML panel")
    return json.dumps(tasks, sort_keys=True).replace("<", "\\u003c")


def document(path):
    body = render(source(path))
    if not body:
        raise ValueError(f"Cannot render {path}")
    return BeautifulSoup(body, "html.parser")


def chapter(path, slug):
    page = document(path)
    # The offline guide should never request live download counters.
    if slug == "start" and page.img:
        page.img.find_parent("p").decompose()
    if page.img:
        raise ValueError(f"External image in offline guide at {path}")
    for heading in page.select("[id]"):
        heading["id"] = slug + "-" + heading["id"].removeprefix("user-content-")
    for link in page.select("a[href]"):
        url = urlsplit(link["href"])
        if url.scheme:
            continue
        target = (ROOT / path).parent / unquote(url.path) if url.path else ROOT / path
        relative = target.resolve().relative_to(ROOT).as_posix()
        if relative in PAGES:
            anchor = unquote(url.fragment).removeprefix("user-content-")
            link["href"] = "#" + PAGES[relative][0] + ("-" + anchor if anchor else "")
        else:
            if target.suffix not in {".csv", ".json", ".py", ".ipynb", ".txt", ".md", ".cff"}:
                raise ValueError(f"Unexpected download {target}")
            payload = base64.b64encode(target.read_bytes()).decode()
            link["href"] = f"data:application/octet-stream;base64,{payload}"
            link["download"] = target.name
    for code in page.select("code.language-math"):
        math = convert(code.get_text(), display="block")
        code.parent.replace_with(BeautifulSoup(math, "html.parser"))
    for table in page.select("table, math"):
        table.wrap(page.new_tag("div", attrs={"class": "scroll", "tabindex": "0"}))
    if slug == "start":
        page.h1.find_next_sibling("p").insert_after(
            BeautifulSoup(source("docs/smoothing.html"), "html.parser")
        )
    if slug == "compare":
        page.h1.find_next_sibling("p").insert_after(
            BeautifulSoup(source("docs/comparison.html"), "html.parser")
        )
    return f'<article id="{slug}">{page}</article>'


def shell(body, title):
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{source("docs/guide.css")}</style></head>
<body>{body}</body></html>"""


def build():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    links = []
    chapters = []
    for path, (slug, label) in PAGES.items():
        group = {"start": "Library", "results": "Evidence", "develop": "Project"}.get(slug)
        if group:
            links.append(f'<span class="group">{group}</span>')
        links.append(f'<a href="#{slug}">{label}</a>')
        chapters.append(chapter(path, slug))
    body = f"""<div class="book">
    <aside><a class="brand" href="#start"><b>μ</b>target encoding</a>
    <button id="menu" aria-expanded="false" aria-controls="sections">Menu</button>
    <nav id="sections">{"".join(links)}</nav></aside>
    <main>{"".join(chapters)}</main></div>
    <script type="application/json" id="scores">{comparison()}</script>
    <script>{source("docs/guide.js")}</script>"""
    guide = shell(body, "Target encoding · Library guide")
    dom = BeautifulSoup(guide, "html.parser")
    anchors = [node["id"] for node in dom.select("[id]")]
    if len(anchors) != len(set(anchors)):
        raise ValueError("Duplicate section IDs")
    for link in dom.select('a[href^="#"]'):
        if link["href"][1:] not in anchors:
            raise ValueError(f"Missing section {link['href']}")
    pypi = document("docs/pypi.md")
    if any(
        not urlsplit(link["href"]).scheme and not link["href"].startswith("#")
        for link in pypi.select("a[href]")
    ):
        raise ValueError("PyPI requires absolute document links")
    for table in pypi.select("table"):
        table.wrap(pypi.new_tag("div", attrs={"class": "scroll"}))
    preview = shell(f'<main class="preview">{pypi}</main>', "Target encoding · PyPI preview")
    (OUTPUT / "index.html").write_text(guide, encoding="utf-8")
    (OUTPUT / "pypi.html").write_text(preview, encoding="utf-8")
    print(f"Built {len(PAGES)} chapters and PyPI preview in {OUTPUT}")


if __name__ == "__main__":
    build()
