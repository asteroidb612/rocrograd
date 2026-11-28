# rocrograd × Roclet

This directory is a small host-level fork of [Roclet](https://github.com/ageron/roclet)
for the rocrograd library. It lives in the `roclet` branch, which is based on the
repository's `expression-language` branch.

The compiler is unchanged. The fork adds:

- a **rocrograd base manifest** (`web/rocrograd-base.json`) containing the pinned
  `Expr.roc`, `Net.roc`, and `Graphviz.roc` sources;
- a **self-contained link** export (`#r1.<base>.<payload>`) that stores the
  notebook source plus a line diff against that base;
- four **rocrograd example notebooks** in `rocrograd/`: Karpathy's neuron and
  his first `+`/`*` expression, each written in andy, the expression language
  parsed by `Expr.roc` (`*-andy.roc`), and with the `Net` API (`*-api.roc`).
  The neuron in andy is the “rocrograd: scalar autograd” demo on the home page;
- a **rocrograd bar** under the editor header with always-visible example
  buttons (Neuron with dsl, Neuron in roc, Example with dsl, Example in roc),
  and a primary **Copy share link** button at the right of the header. Roclet's
  own menus are collapsed behind the Roclet button by default;
- **Expr.roc** and **Net.roc** buttons in that bar, which open a read-only,
  highlighted view of the active notebook's copy of each file;
- a `Net` type module and `cli.roc` split, so the library is importable by both
  the CLI and browser notebooks.

Nothing about a shared link is uploaded. The fragment stays in the browser; the
compiler and notebook engine still run locally in WebAssembly.

## Run it

```bash
# From the repository root.
python3 roclet/tools/fetch-runtime.py        # pinned compiler/runtime artifacts
python3 roclet/tools/build-rocrograd-base.py # regenerate the base manifest
cd roclet
python3 -m http.server 8000
# open http://127.0.0.1:8000/web/edit.html?example=neuron-dsl
```

`fetch-runtime.py` downloads the published Roclet runtime into `artifacts/`,
which is gitignored. If you want to build the adapter yourself, follow Roclet's
normal build instructions instead; the host changes here do not require it.

## Publish it

The public copy is <https://asteroidb612.github.io/rocrograd/>, served by
GitHub Pages from the `gh-pages` branch of `asteroidb612/rocrograd`. The publish
script makes the root page the editor, opening the neuron-with-dsl example, and
moves Roclet's home page to `home.html`. Use `--preview` to serve that layout
locally.
After fetching the runtime and testing locally, deploy from the repository root:

```bash
python3 roclet/tools/publish-pages.py             # publish
python3 roclet/tools/publish-pages.py --dry-run   # show what would change
```

It needs `git` push access and a logged-in `gh`. It regenerates the base
manifest and publishes your local `artifacts/`. If the library base differs from
the published one, it stops unless you pass `--allow-new-base`.

## Link to an example

Append one of these to the site address, for instance in a notebook's Markdown:
`?example=neuron-dsl`, `?example=neuron-roc`, `?example=example-dsl` or
`?example=example-roc`.

## How links work

- The app ships a content-addressed base, currently `rg-…`.
- Sharing a notebook serializes its source and every project file.
- A project file that matches the base is omitted.
- A changed base file is stored as a line diff.
- A new project file is stored whole.
- Opening a link checks the base id, applies the deltas, verifies the source and
  each patched file, and opens an editable browser draft.

If a library change is intentional, regenerate the base. Old links keep working
only while the app still ships their base id. For a release, retain the old base
manifest or migrate the links deliberately rather than silently applying a diff
to a different library.

## Current status

The starter notebook runs and the share-link round trip is exercised in Chrome.

The computation graph is drawn in the notebook as SVG (`Net.svg` /
`Net.svg_of`, built on `Graphviz.to_svg`). The layout is pure Roc: a
left-to-right layered layout with barycenter ordering, not real Graphviz.
`Net.display` still returns an Edotor URL for the CLI. `Display.svg` caps markup at
16 KiB; the neuron graph is about 4.5 KiB.

Check the examples, the toolbar, and share links in headless Chrome:

```bash
cd roclet
node tools/browser-check.mjs --chrome "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  --page "web/edit.html?example=neuron-dsl" --script tools/browser-rocrograd-probe.mjs
```
