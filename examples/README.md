# Examples

Each folder holds ordinary application code in one file and its check in another. The application
code never imports Hollowtrace.

| Folder | What it shows | Run it from inside the folder |
| --- | --- | --- |
| [`openai_agent`](openai_agent) | ContextLoss with the real OpenAI SDK and an offline transport | `hollowtrace contextloss check_context.py:run --config hollowtrace.toml` |
| [`claude_code`](claude_code) | ContextLoss with the real Claude Code and an MCP server | `hollowtrace contextloss check_claude.py:run` |
| [`coding_agents`](coding_agents) | ContextLoss with the real Codex or Antigravity and an MCP server | `hollowtrace contextloss check_agents.py:codex`, or `:antigravity` |
| [`sqlite_memory`](sqlite_memory) | GhostMemory with a store that keeps deletion records outside its backup | `hollowtrace ghostmemory check_memory.py:open_store` |
| [`chroma_memory`](chroma_memory) | GhostMemory with Chroma on disk | `hollowtrace ghostmemory check_memory.py:open_store --scenario backup-restore --scenario delayed-update` |
| [`mem0_memory`](mem0_memory) | GhostMemory with Mem0 and local Qdrant, for several users | `hollowtrace ghostmemory check_memory.py:open_store --scenario backup-restore --scenario shared-deletion --scenario separate-users` |
| [`pgvector_memory`](pgvector_memory) | GhostMemory with Postgres and pgvector, for several users | `hollowtrace ghostmemory check_memory.py:open_store --scenario backup-restore --scenario shared-deletion --scenario separate-users` |
| [`ci`](ci/hollowtrace.yml) | All of them in GitHub Actions, except `claude_code` and `coding_agents` | Copy the file into your repository |

Only `claude_code` and `coding_agents` call a model. They need the agent, signed in, and use a little of your
plan: one short question. The others need no API key or model. The stores use an embedding that counts words. Install what an
example uses:

| Folder | Packages |
| --- | --- |
| `openai_agent` | `openai` |
| `chroma_memory` | `chromadb` |
| `mem0_memory` | `mem0ai` |
| `pgvector_memory` | `pgvector "psycopg[binary]"`, and a Postgres server for tests |

The last one creates a schema for each scenario and drops it at the end. Tell it where the server is:

```console
docker run -d -p 127.0.0.1:5432:5432 -e POSTGRES_PASSWORD=test pgvector/pgvector:pg17
export TEST_POSTGRES_URL=postgresql://postgres:test@localhost:5432/postgres
```

In PowerShell, use `$env:TEST_POSTGRES_URL = "..."`.

## Break them

All checks pass as they are. To see them fail, change one line:

- In `openai_agent/agent.py`, let `prepare_for_model` keep only `result["orders"][:40]`. The check
  exits with 1 and reports 60 missing records.
- In `claude_code/shop_server.py`, let `prepare_for_model` send only `orders[:20]`. The check exits with 1
  and reports 40 missing records. `hollowtrace contextloss recorded.jsonl` shows such a run without Claude
  Code. We removed everything from the recording but the tool call, its result and the answer.
- In `coding_agents/shop_server.py`, do the same. The check exits with 1 and reports 40 missing records.
- In `sqlite_memory/memory_store.py`, remove the call to `_apply_deletions()` in `__init__`. The
  check exits with 1 and reports that the deleted memory came back after the backup was restored.
- In `chroma_memory/memory_store.py` or `mem0_memory/memory_store.py`, do the same.
- In `pgvector_memory/memory_store.py`, let `_apply_deletions` delete by text and not by ID, as a store
  that removes duplicates might. The check exits with 1 and reports that another user lost a memory.

`python scripts/check.py` does this for `openai_agent` and `sqlite_memory` in a temporary copy and
verifies both outcomes. `python scripts/check.py --stores` does it for the other three stores. The tests
run `claude_code` and `coding_agents` with stand-ins for the agents.
