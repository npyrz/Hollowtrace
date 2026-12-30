# MCP tool discovery against eight open-source servers

On December 30, 2026, the **Hollowtrace 0.5.0 wheel from PyPI** discovered 125 tool
entries across eight local stdio servers. All 26 checks returned the expected result.
The most useful failure came from changing a real Playwright setting.

## Catch a missing Playwright capability

A server can start normally while a tool your agent needs is unavailable. With Playwright
0.0.88, requiring `browser_pdf_save` produced the following results.

| Playwright options | Tools listed | Hollowtrace result | Exit |
| --- | ---: | --- | ---: |
| `--isolated --headless` | 25 | `missing-tool` for `browser_pdf_save` | 1 |
| `--isolated --headless --caps pdf` | 26 | `clean` | 0 |

Only the PDF tool was added. No PDF was created. To try this after setup below, run
the following command from the repository root, then append `--caps pdf` and run it again.

```bash
.validation/mcp/env/bin/hollowtrace mcp --require-tool browser_pdf_save -- \
  .validation/mcp/node_modules/.bin/playwright-mcp --isolated --headless
```

## Baseline results

Each row covers three fresh launches. Discovery alone returned `clean` (0), requiring
the listed tool returned `clean` (0), and requiring `hollowtrace_absent_tool` returned
exactly one `missing-tool` finding (1). Each server advertised the same names on all three
launches. The two PDF checks above are separate from these totals.

| Server | Published package | Version | Tools | Required tool |
| --- | --- | --- | ---: | --- |
| Chrome DevTools | `chrome-devtools-mcp` | 1.17.0 | 38 | `click` |
| Playwright | `@playwright/mcp` | 0.0.88 | 25 | `browser_click` |
| Filesystem | `@modelcontextprotocol/server-filesystem` | 2.6.0 | 18 | `list_directory` |
| Everything | `@modelcontextprotocol/server-everything` | 2.5.1 | 16 | `echo` |
| Git | `mcp-server-git` | 2026.12.25 | 15 | `git_status` |
| Memory | `@modelcontextprotocol/server-memory` | 2.2.4 | 9 | `create_entities` |
| Time | `mcp-server-time` | 2026.12.25 | 3 | `get_current_time` |
| Sequential Thinking | `@modelcontextprotocol/server-sequential-thinking` | 2.2.2 | 1 | `sequentialthinking` |

[Full tool lists](catalogs.json) · [Test runner](check_servers.py)

We chose [Microsoft Playwright](https://github.com/microsoft/playwright-mcp),
[Chrome DevTools](https://github.com/ChromeDevTools/chrome-devtools-mcp) and six
[MCP reference servers](https://github.com/modelcontextprotocol/servers) to cover
browser automation, local data, utilities and a protocol test server. The sample includes
both npm and PyPI packages. It is not a ranking.

## Scope and limits

Hollowtrace checked initialization, tool discovery, names and the outer shape of tool
schemas. It never called a tool. A clean result says nothing about returned data, permissions,
nested schema validity, browser operation, remote transports or what a model receives.

Each check used a fresh temporary working directory and home, with only `PATH`, `HOME`
and `CI` passed to the process. Filesystem got an empty directory and Git an empty
repository. The browser servers used isolated headless settings. Chrome usage statistics
and CrUX were disabled. This is process isolation only. Server code runs with local user
permissions and network access.

## Reproduce the run

Recorded on macOS 27.3.1 arm64 with Python 3.11.15, Node 25.2.1, npm 11.6.2 and Git
2.54.0. Run from the repository root on macOS or Linux. Setup downloads pinned packages
and uses the ignored `.validation/mcp` directory. This is separate from the seven public
validation cases and the offline release checks.

```bash
mkdir -p .validation/mcp
cp validation/mcp/package*.json .validation/mcp/
(cd .validation/mcp && npm ci --ignore-scripts --no-fund --no-audit)
python3.11 -m venv .validation/mcp/env
.validation/mcp/env/bin/python -m pip install --only-binary=:all: hollowtrace==0.5.0 -r validation/mcp/requirements.txt
.validation/mcp/env/bin/python validation/mcp/check_servers.py > .validation/mcp/results.json
diff -u validation/mcp/catalogs.json .validation/mcp/results.json
```

The runner fails on an unexpected exit code, status, finding, error or change in the tool
list across launches. An empty diff confirms the same baseline catalogs as this recording.
