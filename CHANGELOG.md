# Changelog

Hollowtrace follows [semantic versioning](https://semver.org). Before 1.0, a minor version can change
the Python API. The JSON report has its own `schema_version`.

## 0.5.0 (2026-12-30)

### Added

- `hollowtrace mcp -- python server.py` checks a local MCP server's tool names and basic schema
  structure without calling tools. Use `--require-tool NAME` to catch missing tools in CI.

## 0.4.3 (2026-12-30)

### Fixed

- ContextLoss no longer reports a loss when a list arrives intact as one text block per element and some of them are plain
  strings, or when the agent joins these blocks with line breaks. MCP servers send lists this way. The findings were
  `replaced-by-text` or `changed-type`. If something is missing, the finding now names it, for example `missing-record`.

## 0.4.2 (2026-12-24)

### Fixed

- `hollowtrace claude` no longer offers your browser to the model. If Claude in Chrome was turned on, the model saw its
  tools, although the command switches all others off. Claude Code itself refused the one call that we saw.

## 0.4.1 (2026-12-24)

### Fixed

- `hollowtrace opencode` explains why OpenCode's free models refuse it. Their own message, "Free usage limit reached",
  sounds as if waiting would help, but they refuse an agent whose other tools are switched off.

## 0.4.0 (2026-12-24)

### Added

- `hollowtrace codex`, `hollowtrace antigravity` and `hollowtrace opencode` check your MCP server with these agents,
  without any code, as `hollowtrace claude` does. For OpenCode, they compare the request to the model. For Codex, what
  the script of the model received and whether Codex cut what it printed. For Antigravity, what it received from the
  tool, because it does not show its requests.
- [Connect your own agent](docs/your-agent.md) has the steps for an agent of your own, also in another language or
  already deployed.

## 0.3.0 (2026-12-24)

### Added

- GhostMemory has a new scenario, `separate-users`. It reports `other-user-memory-found` if one user can find the
  memory of another, also after a summary, a new search index or a restored backup.
- ContextLoss checks that facts which you name survive when the history of a conversation is summarized or cut.
  Use `--fact NAME=TEXT`, `[[contextloss.fact]]` or `ContextPolicy(facts=[Fact(...)])`. The finding is `missing-fact`.
  A run that never shortened the history is incomplete.
- `hollowtrace claude "QUESTION" --mcp NAME` checks what Claude Code received from your MCP server, without any
  code. It uses the Claude Code that is installed, with its login. It does not see what gets lost inside the
  server.
- ActionLoss: tools wrapped with `recorder.tool` are also checked for arguments that the model gave and that
  never arrived, or arrived with another value. The findings are `missing-argument` and `changed-argument`, and
  `unclear-argument` makes a run incomplete. Rules in the policy can allow them.
- A guide and an example that check what Codex or Antigravity received from an MCP server. They work with a
  subscription and need no API key.

### Changed

- A run of a wrapped tool whose arguments differ from the model's call is matched by its result. Such a check was
  incomplete with `unmatched-run` before. It can now end as a violation, or as clean if only a `null` or a
  default was left out. If you record replies with `recorder.reply`, a check that was clean can also find a lost
  argument.

## 0.2.2 (2026-12-24)

### Added

- A guide and an example that check what Claude Code gave its model. They work with a Claude subscription and
  need no API key.

### Fixed

- Requests of an Anthropic message thread carry only new messages. ContextLoss no longer says that they dropped
  the earlier calls, and `--history all` no longer reports a loss there. The Anthropic SDK's tool runner uses
  such threads by default.

## 0.2.1 (2026-12-24)

### Security

- A model request with JSON beyond Python's limits, such as a number with thousands of digits, was skipped
  without a word. If a result was lost in it, the run could end as clean. It is now incomplete.
- Control characters and line breaks in names and IDs are escaped in terminal output. A crafted call ID
  could change the terminal or give GitHub Actions a command through the log.
- GhostMemory refuses to back up or restore a data directory that the store replaced with a link. It worked
  on the folder behind the link before.
- The package on PyPI is built in a job that installs only pinned build tools.

### Fixed

- A result or request that is nested very deeply, and a malformed `tool_calls`, no longer crash the check. A name
  that is not valid Unicode no longer crashes the GitHub summary.
- Traces with line separators such as U+2028 inside a value can be read.

## 0.2.0 (2026-12-24)

### Added

- A `context_recorder` fixture for pytest. A test that uses it fails by itself if a tool result did not
  arrive intact or the check could not finish. `@pytest.mark.context_policy` and the
  `hollowtrace_config` setting choose the policy.
- `@recorder.tool` records a tool, sync or `async`, without its call ID. The check finds the call by its
  name and arguments. `recorder.reply` helps where the provider keeps the history.
- `hollowtrace.langchain.ContextCallback` records LangChain and LangGraph agents, for any model class and
  without changes to tools.
- Three GhostMemory scenarios. `stale-cache` searches in a second session that was open during the deletion,
  `outdated-index` rebuilds the search index after it, and `shared-deletion` checks that one user's deletion
  leaves another user's memories alone. They run only if you name them.
- Examples that connect GhostMemory to Chroma, Mem0 and Postgres with pgvector.
- `--github-summary`, and `--hollowtrace-github-summary` for pytest, show findings on the page of a GitHub
  Actions run. Values, record keys and IDs stay out of it.
- ContextLoss reads Bedrock Converse requests. `recorder.on_aws_request` connects it to `boto3`.
- ContextLoss reads Ollama requests. They have no call IDs, so results are matched by tool name and
  content. If that leaves more than one possibility, the run is incomplete.

## 0.1.1 (2026-12-24)

### Added

- ContextLoss reads Gemini requests, from `generateContent` and from the Interactions API, and its hook
  works with the Google Gen AI SDK.
- GhostMemory accepts `async` stores, and a `search` that returns dictionaries or pairs with a score. A
  result it cannot read is explained.
- CI runs every check on macOS as well.
- The package is on PyPI: `pip install hollowtrace`.

### Fixed

- ContextLoss no longer reports a missing result when an unrelated request, such as one for a title,
  goes out before the request that delivers it. It adds a `side-request` note instead.
- A result sent in a form that ContextLoss cannot read, such as Bedrock Converse or Ollama's native
  API, makes the run incomplete. It is no longer reported as lost.

## 0.1.0 (2026-12-23)

First version.

### ContextLoss

- `ContextRecorder` captures raw tool results, optional stages and outgoing model requests. A hook for
  `httpx` and `httpx2` clients reads the exact request body that an SDK sends.
- Reads OpenAI Chat Completions, OpenAI Responses, Anthropic Messages and a neutral format.
- Reports missing, changed and added records and fields, broken or cut text, results missing from
  later requests and results under the wrong call ID. Names the earliest recorded step that changed.
- Policies for record keys, history and intentional differences, in Python or TOML.

### GhostMemory

- `check_memory` runs deletion against your own store in disposable directories and tells memories
  that never left from memories that came back.
- Scenarios for derived summaries, restored backups, delayed updates and reset.

### Command line

- `hollowtrace demo`, `hollowtrace contextloss` and `hollowtrace ghostmemory`, with versioned `--json`
  and the exit codes 0, 1 and 2.
