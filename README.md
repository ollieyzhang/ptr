# Online RL on TZKM: documentation

The guide for training online RL on the TZKM robots (tzkm0004 and tzkmc0003) with the `ptr` code. The sources are Sphinx + MyST
Markdown. Start with `onlinerl/index.md`; the site has four sections: Prerequisites, Main, Optional and Notes.

You can read the `.md` files directly, but the tables, figures and links look right only in the built HTML site.

## View the site locally

```sh
# 1. once: a separate virtual environment for the docs (not ptr's uv environment)
uv venv --python 3.10 .venv-docs
uv pip install --python .venv-docs/bin/python -r requirements.txt

# 2. build and view
./visualize.sh serve        # build if needed, then serve _build/html at http://localhost:8000
```

`visualize.sh` takes a mode and an optional port (default 8000):

| Command | What it does |
|---|---|
| `./visualize.sh serve [port]` | builds the site if `_build/html` is missing, then serves it over HTTP |
| `./visualize.sh open [port]` | builds if needed, then opens `_build/html/index.html` directly in the browser (`file://`) |
| `./visualize.sh live [port]` | live reload: rebuilds on every saved edit and opens a browser tab (needs `sphinx-autobuild`, installed by the step above) |

Stop `serve` or `live` with Ctrl-C.

## Build by hand

```sh
.venv-docs/bin/sphinx-build -W --keep-going -b html . _build/html     # or: make html (with the venv activated)
```

The build uses `-W`, so any warning (a broken link, a missing page) fails it. After you change the stylesheet
(`_static/custom.css`) or the theme, add `-E` to force a full rebuild; otherwise Sphinx may not copy the new file.

## Layout

| Path | Contents |
|---|---|
| `index.md` | landing page |
| `onlinerl/` | the guide: `index.md` (reading order) and one page per topic, with the screenshot in `onlinerl/images/` |
| `conf.py`, `_static/`, `_templates/` | Sphinx configuration, stylesheet, sidebar template |
| `requirements.txt` | the build dependencies |
