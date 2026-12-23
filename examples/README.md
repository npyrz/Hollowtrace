# Examples

Each folder holds ordinary application code in one file and its check in another. The application
code never imports Hollowtrace.

| Folder | What it shows | Run it from inside the folder |
| --- | --- | --- |
| [`openai_agent`](openai_agent) | ContextLoss with the real OpenAI SDK and an offline transport | `hollowtrace contextloss check_context.py:run --config hollowtrace.toml` |
| [`sqlite_memory`](sqlite_memory) | GhostMemory with a store that keeps deletion records outside its backup | `hollowtrace ghostmemory check_memory.py:open_store` |
| [`ci`](ci/hollowtrace.yml) | Both checks in GitHub Actions | Copy the file into your repository |

The first one needs the OpenAI SDK (`python -m pip install openai`). Neither needs an API key.

## Break them

Both checks pass as they are. To see them fail, change one line:

- In `openai_agent/agent.py`, let `prepare_for_model` keep only `result["orders"][:40]`. The check
  exits with 1 and reports 60 missing records.
- In `sqlite_memory/memory_store.py`, remove the call to `_apply_deletions()` in `__init__`. The
  check exits with 1 and reports that the deleted memory came back after the backup was restored.

`python scripts/check.py` makes these two changes in a temporary copy and verifies both outcomes.
