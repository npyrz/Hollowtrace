# Validation against public projects

Seven cases run Hollowtrace against public data, public simulators and two bugs that were reported
in public. They answer one question: does Hollowtrace report exactly what went wrong, and nothing
else?

The latest recorded results are in [`results/RESULTS.md`](results/RESULTS.md).

For local server discovery, see the separate [MCP compatibility checks](mcp/README.md).

## Run them yourself

You need a virtual environment with Python 3.11 or newer, network access for the first step and about 1 GB of disk space.
Everything goes into `.validation/` in this repository.

```console
python -m pip install -e ".[dev]"
python validation/prepare.py
python validation/run.py
```

`prepare.py` downloads pinned files, checks their SHA-256 and builds five isolated environments from
exact versions. `run.py` builds a wheel, installs it into each environment and runs every case in a
directory outside this repository. Outbound connections are blocked from the first line of each case.

Run one case with `python validation/run.py mem0-6411`. The command that a release needs is
`python scripts/check.py --full`, which runs these cases after all other checks.

A case that is not prepared counts as incomplete, and the exit code is 2. It is never skipped.

The workflow `.github/workflows/validation.yml` runs the full check on hosted Windows and Linux
machines. It is started by hand and shows its own results. The recorded ones come from a local run.

## What each case does

| Case | What is real | What is ours |
| --- | --- | --- |
| `chicago-311` | 100 service requests, the OpenAI SDK | Request IDs, the agent, the lost fields |
| `tau2-bench` | Simulators, databases, tasks and expected states of three domains, the OpenAI SDK | The scripted agent, the lost fields |
| `bfcl` | Questions, reference calls and simulators of two long multi-turn tasks, the OpenAI SDK | The scripted agent, the damaged response, the lost result |
| `longmemeval-v2` | Six sessions, one question and the answer matcher | The secrets, the memory store, the backup |
| `mem0-qdrant` | Mem0 and Qdrant on disk | The memories, word-count embeddings |
| `fastmcp-3717` | FastMCP server, response limiter and client in an affected and a fixed version | The tool and its orders |
| `mem0-6411` | Mem0 and Qdrant on disk in an affected and a fixed version | The memories, one simulated filesystem condition |

The scripted agents make these runs repeatable. They also mean that nothing here is a benchmark
score, and nothing here says how often real applications have these problems.

## Frozen fixtures

The normal test suite must work offline, so `tests/test_validation_cases.py` replays the same case
files from [`fixtures/`](fixtures/NOTICE.md). A full run proves that those recordings still match the
pinned originals.

To record a fixture again, run `validation/run.py` once so that Hollowtrace is installed in the
environments. Then run the case file with `--freeze`, for example:

```console
.validation/envs/benchmarks/bin/python validation/cases/bfcl.py --live .validation/sources --freeze
```

On Windows the interpreter is `.validation\envs\benchmarks\Scripts\python.exe`. Then update the
checksum in `sources.json`. The Chicago rows come from a live portal, so
`python validation/prepare.py --select-chicago` can return different rows over time.
