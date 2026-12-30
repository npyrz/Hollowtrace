# Contributing

Thank you for helping. Bug reports with a small failing example are as welcome as code.

## Set up

You need Python 3.11 or newer.

PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/check.py
```

Linux and macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python scripts/check.py
```

If pip reports a missing file on Windows, the path is too long. Clone into a shorter one.

`scripts/check.py` is the only command you need before a pull request. CI runs the same one on
Windows, Linux and macOS. It works offline and covers formatting, lint, types, tests, generated
documentation, a fresh checkout, the built package and the examples. If it cannot run a check, it
says so and fails.

`python scripts/check.py --full` adds the seven public validation cases. Run it for changes to a
detector. [`validation/README.md`](validation/README.md) explains the setup, which downloads about
1 GB.

`python scripts/check.py --stores` runs the examples with Chroma, Mem0 and pgvector. It needs
`python -m pip install -e ".[dev,stores]"` and a Postgres server, see
[`examples/README.md`](examples/README.md). CI does this on Linux.

## Good first contributions

- **Add a memory store.** [Contribute an adapter](docs/memory-stores.md#contribute-an-adapter) lists
  the five steps, including how to prove that the adapter detects a failure.
- **Add a request format.** `hollowtrace/contextloss/requests.py` reads each provider's format in a
  few lines. Add one there, and add its shape to the parametrized test in
  `tests/test_contextloss_requests.py`.
- **Report a confusing message.** All sentences are in the two `messages.py` files.

## How the code is organized

| Path | Purpose |
| --- | --- |
| `hollowtrace/contextloss/` | Recording, reading requests, comparing, policies |
| `hollowtrace/ghostmemory/` | Scenarios, the store interface, disposable directories |
| `hollowtrace/pytest_plugin.py`, `langchain.py` | Optional integrations. Nothing else imports them |
| `hollowtrace/report.py` | Findings, exit codes and JSON, shared by both |
| `hollowtrace/cli.py`, `render.py`, `terminal.py` | The command line |
| `hollowtrace/github.py` | The summary on the page of a GitHub Actions run |
| `hollowtrace/demo/` | The demo. It uses the public API only |
| `examples/` | Small applications with their checks |
| `validation/` | The seven public cases and their results |
| `scripts/` | Release checks and generated documentation |

## Release a version

For maintainers. Publishing needs no token, but PyPI must know the workflow. Do this once: under
[Publishing](https://pypi.org/manage/account/publishing/), add a GitHub publisher with project
`hollowtrace`, owner `npyrz`, repository `hollowtrace`, workflow `publish.yml` and environment `pypi`.

1. Set `__version__` in `hollowtrace/__init__.py` and date the entry in `CHANGELOG.md`.
2. Merge that, then publish a GitHub release with the tag `v` plus the version.
3. `.github/workflows/publish.yml` checks the tag, runs every check, then builds the package in a clean job
   from the exact versions in `.github/build-requirements.txt` and uploads it. To update them, change a
   version there and copy the SHA-256 of its wheel from PyPI. CI tries every change.

A version on PyPI can never be replaced, only followed by a new one.

## Rules that tests enforce

- The two engines never import each other, and the package only imports the standard library.
- No message, report or exception contains a raw value. If you add a message, it names fields, counts
  and positions.
- If something is unclear, the result is `incomplete`, never `clean`.
- GhostMemory only deletes what the current run created.
- Numbers, tables, images and outputs in the README are generated. Run
  `python scripts/render_docs.py` after a change that affects them. Do not edit them by hand.
  The GIFs use `python scripts/render_gif.py` with Pillow. Add `--demo mcp` or `--demo claude` to update one.

Never add real customer data, credentials or private traces to an issue, a test or a fixture. Use
synthetic data.
