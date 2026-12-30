<img src="assets/icon.svg" width="64" height="64" alt="">

# Hollowtrace

**Check your MCP server before an agent tries to use it.**

Hollowtrace finds missing tools, dropped records, changed arguments and deleted memories that
come back. Start with a local MCP server you trust. Replace `python server.py` with the command
that starts it.

```console
uvx hollowtrace mcp -- python server.py
```

Hollowtrace lists the tools and checks their names and schemas without calling them. The server
runs with your permissions. You need no model or API key for the check itself.

<img src="docs/images/mcp-check.gif" alt="Hollowtrace expects list_orders but the server advertises list_order. Restoring the missing s in the server registration makes the same check pass.">

**Catch a rename in CI.** Require the exact name your agent uses. A missing tool exits with
code 1. If the check cannot finish, it exits with code 2.

```console
uvx hollowtrace mcp --require-tool list_orders -- python server.py
```

[Try the example server](#check-an-mcp-server-without-an-agent) · [Run the standalone demo](#try-it) · [Install with pip](#install)

## What happens after a tool runs?

Your tool returned 100 orders. The model saw 40. Nothing raised an error.
Hollowtrace can also test what happens inside your agent:

- **ContextLoss** compares every tool result with the model request that follows it. It names each
  record and field that your own code dropped, changed or cut off in between. It also checks that the
  [facts you name](#did-the-facts-survive-the-summary) survive when a long conversation is summarized.
- **ActionLoss** compares the arguments that the model gave with those that your tool received. A refund of
  50 that loses its `amount` on the way may refund everything.
- **GhostMemory** deletes a memory through your own store and then looks for it again, after an old
  backup is restored, a delayed update arrives or a summary was made from it. It also checks that
  [no user finds the memory of another](docs/memory-stores.md#leaks-between-users).

These checks run in your tests and in CI. The core has no dependencies and needs no account, API key, model
or network.

## Try it

With [uv](https://docs.astral.sh/uv/), there is nothing to install:

```console
uvx hollowtrace demo
```

Or with Python 3.11 or newer, best in a [virtual environment](#install):

```console
python -m pip install hollowtrace
hollowtrace demo
```

The demo takes about a second and uses synthetic data. This is its first half:

<!-- generated: demo-contextloss -->
<img src="docs/images/demo-contextloss.svg" alt="Terminal output: a query returns 100 orders, a limit keeps 40, and Hollowtrace reports that 60 records, including order 87, never reached the model request.">
<!-- end -->

The fix is usually one line. Send the whole result, or compute the answer from the whole result:

```python
content = json.dumps(orders[:40])  # before: orders 41 to 100 are gone, and nobody is told
content = json.dumps(orders)  # after
```

## Check an MCP server without an agent

From the repository root, try the bundled shop server with Python 3.11 or newer:

```console
python -m hollowtrace mcp -- python examples/coding_agents/shop_server.py
```

You should see `list_orders` and a clean result. Try adding `--require-tool refund` before
`--` to see a missing tool. The check reads every page of the tool list over standard input
and output. It checks the outer shape of input and output schemas, including `properties`
and `required`. It does not validate nested schemas or tool results.

See [the open-source server checks](validation/mcp/README.md) for a Playwright example where
adding `--caps pdf` makes a missing tool available.

For CI, name each tool that must be available. For example, this fails if `list_orders` disappears:

```console
hollowtrace mcp --json --require-tool list_orders -- python server.py
```

Repeat `--require-tool` for more tools. Use `--timeout 30` to change the 60-second discovery limit.
[Reports](docs/reports.md#mcp-tool-discovery) include tool names. To check what reaches a model,
use one of the agent commands below.

## Check your MCP server with your own agent

One command asks your agent a question, and compares what your server returned with what arrived. It needs
no code, only the agent that is already installed and signed in:

```bash
hollowtrace claude "How many orders are open?" --mcp shop
```

`shop` is the name of the server in the settings of the agent.

| Command | What it can see |
| --- | --- |
| `hollowtrace claude` | The request to the model |
| `hollowtrace codex` | What the script of the model received, and whether Codex cut what it printed |
| `hollowtrace antigravity` | What Antigravity received. It does not show the request to its model |
| `hollowtrace opencode` | The request to the model. OpenCode's own free models do not work with it |

Your tools really run. Without `--tool NAME`, the model may only use those that the server marks as read-only.
The commands cannot see rows that get lost inside the server. The guide has the details for
[Claude Code](docs/integration.md#with-one-command) and
[the others](docs/integration.md#codex-antigravity-and-opencode).

If you built the agent yourself, [Connect your own agent](docs/your-agent.md) has the steps, in Python or any
other language.

## Install

Install it into a virtual environment. It has no dependencies.

PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install hollowtrace
hollowtrace demo
```

Linux and macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install hollowtrace
hollowtrace demo
```

From a clone, use `python -m pip install .` instead. All other commands on this page are the same in
every shell.

## ContextLoss: what did my agent drop?

Between a tool and the model there is usually code: a row limit, a field filter, a token budget, a
history trimmer. When it removes something important, the tool call still succeeds and the model
still answers.

Give a recorder two things: the raw tool result, and the request body you send. Save this as
`check_orders.py`:

```python
# check_orders.py
import json

from hollowtrace import ContextRecorder


def run(recorder: ContextRecorder) -> None:
    orders = [{"order_id": n, "status": "shipped"} for n in range(1, 101)]
    recorder.tool_result("call_1", orders, tool="list_orders")  # 1. before anything touches it

    call = {"id": "call_1", "type": "function", "function": {"name": "list_orders"}}
    messages = [
        {"role": "assistant", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(orders[:40])},
    ]
    recorder.request({"messages": messages})  # 2. the body you are about to send
```

<!-- generated: contextloss-output -->
```text
$ hollowtrace contextloss check_orders.py:run
ContextLoss  check_orders.py:run

  ✗ 60 of 100 records never reached the model request  missing-record
    tool    list_orders (call_1)
    path    $[*]
    lost    between the tool result and request 1 (record stages to narrow this down)
    which   positions 40–99 (--show-keys prints order_id)
    fix     Look between the tool result and the request for a limit, slice or token
            budget. Send every record, or compute the answer from the full result and
            send that instead.

  violation  1 violation, 0 errors
```
<!-- end -->

The exit code is 1. Send `orders` instead of `orders[:40]` and it is 0.

**With a real SDK** you do not build the request yourself. Attach the recorder to the HTTP client,
and it sees the exact bytes that the SDK is about to send:

```python
from openai import DefaultHttpxClient, OpenAI

http = DefaultHttpxClient(event_hooks={"request": [recorder.on_http_request]})
client = OpenAI(http_client=http)
```

Nor do you need the call IDs. Wrap your tools, and the check finds the call that each run belongs to:

```python
@recorder.tool
def list_orders(region: str) -> list[dict]: ...
```

[`examples/openai_agent`](examples/openai_agent) is a complete check with the OpenAI SDK that runs
offline. [Connect your own agent](docs/your-agent.md) has the steps for yours. The
[integration guide](docs/integration.md) covers Anthropic, Gemini, Bedrock, Ollama,
LangChain, async clients, threads, other providers and rules for data that you drop on purpose.

### With a real model

<img src="docs/images/claude-run.gif" alt="A terminal recording. A shop tool returns 60 orders, but a row limit lets only 20 through. Claude answers that there are 20 orders. Hollowtrace then reports that 40 of 60 records never reached the model request.">

We gave Claude Code a shop tool that returns 60 orders, and put a row
limit of 20 between the tool and the model. The raw result was recorded inside the server:

<!-- generated: claude-output -->
> How many EU orders are there, and how many of them are refunded? Answer in one sentence.
>
> **claude-haiku-5-5:** There are 20 EU orders, and 2 of them (EU-0007 and EU-0014) are refunded.

```text
$ hollowtrace contextloss recorded.jsonl
ContextLoss  recorded.jsonl

  ✗ 40 of 60 records never reached the model request  missing-record
    tool    mcp__shop__list_orders (toolu_01CwVCy6pss5WQXjaMhjuVtb)
    path    $[*]
    lost    between the tool result and request 2 (record stages to narrow this down)
    which   positions 20–59 (--show-keys prints order_id)
    fix     Look between the tool result and the request for a limit, slice or token
            budget. Send every record, or compute the answer from the full result and
            send that instead.

  violation  1 violation, 0 errors
```

Recorded on 2026-12-24 with Claude Code 2.1.358.
<!-- end -->

The right answer is 60 orders, 8 of them refunded. Nothing told the model that 40 were missing, so its
answer sounds as sure as a correct one. [`examples/claude_code`](examples/claude_code) has the recording
and the check. You can run it with a Claude subscription, without an API key. For Codex and Antigravity,
[`examples/coding_agents`](examples/coding_agents) does the same with what they received from your tool.

### What it reports

Missing records and fields, changed values and types, additions, JSON that was cut in the middle, results that vanished from later requests and results sent under the wrong call ID.
Empty, `null`, `0`, `false` and absent are five different things. A lost order counts once, however
many fields it has. Reordering is not a loss.

### Did the facts survive the summary?

Long conversations get summarized or cut to save space. What the summary leaves out is gone for the model.
Name the facts that must stay, and record the requests as usual. Save this as `check_summary.py`:

```python
# check_summary.py
from hollowtrace import ContextRecorder


def run(recorder: ContextRecorder) -> None:
    system = {"role": "system", "content": "You help the customers of a bike shop."}
    history = [
        {"role": "user", "content": "Where is order A-1042? Call me, I do not read email."},
        {"role": "assistant", "content": "It ships on Friday. We will call you."},
        {"role": "user", "content": "Thanks! Which helmet fits a child of six?"},
    ]
    recorder.request({"messages": [system, *history]})
    summary = "The customer asked about a delivery and about helmets."  # from your own code
    history = [{"role": "user", "content": summary}, {"role": "user", "content": "Any news?"}]
    recorder.request({"messages": [system, *history]})
```

<!-- generated: summary-output -->
```text
$ hollowtrace contextloss check_summary.py:run --fact order=A-1042 --fact "call=call me"
ContextLoss  check_summary.py:run

  ✗ 2 facts that must stay are no longer in the request  missing-fact
    facts   order, call
    lost    after request 1, in request 2
    fix     Look at how the history is summarized or cut. Tell the summary to keep them,
            or send them outside of the history, for example in the system prompt. If
            the summary uses other words, add those to the fact. If this is a new
            conversation, use a new trace ID.

  violation  1 violation, 0 errors
```
<!-- end -->

This looks for your texts, not for their meaning. If other wordings will do, name them too. If the history
never got shorter, the run is incomplete, because nothing was tested. The
[guide](docs/integration.md#facts-that-must-survive-a-summary) has the rules.

## ActionLoss: did the tool do what the model asked?

A lost row gives a wrong answer. A lost argument does the wrong thing. Schemas, wrappers and dispatch code
can drop an argument that they do not know, without an error.

Wrap your tool, and the same check compares its arguments too. Save this as `check_refund.py`:

```python
# check_refund.py
import json

from hollowtrace import ContextRecorder


def run(recorder: ContextRecorder) -> None:
    @recorder.tool
    def refund(order_id: int, amount: float | None = None) -> dict:
        return {"order_id": order_id, "status": "refunded"}  # all of it, without an amount

    function = {"name": "refund", "arguments": '{"order_id": 87, "amount": 50}'}  # from the model
    arguments = json.loads(function["arguments"])
    result = refund(arguments["order_id"])  # nobody passes the amount on
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "call_1", "function": function}]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(result)},
    ]
    recorder.request({"messages": messages})
```

<!-- generated: actionloss-output -->
```text
$ hollowtrace contextloss check_refund.py:run
ContextLoss  check_refund.py:run

  ✗ The argument amount never reached the tool, so it used its default  missing-argument
    tool    refund (call_1)
    path    $.amount
    lost    between the model's call and the tool
    fix     Look between the model's call and the tool for a schema, signature or
            wrapper that leaves it out. Pass it on, or return an error so that the model
            knows.

  violation  1 violation, 0 errors
```
<!-- end -->

Conversions such as `"5"` to `5`, a dropped `null` and arguments that your application adds are not losses.
The [integration guide](docs/integration.md#check-the-arguments) says what counts and what the check needs.

## GhostMemory: do deleted memories come back?

A user asks your agent to forget something. The delete works. A month later someone restores a
backup, or an offline device syncs an old write.

<!-- generated: demo-ghostmemory -->
<img src="docs/images/demo-ghostmemory.svg" alt="Terminal output: a deleted memory is absent, then found again after an old backup is restored. With a deletion record it stays gone.">
<!-- end -->

Give GhostMemory a class or function that opens your store. It needs `add`, `delete`, `search` and
`close`, which may be `async`. Save this as `check_memory.py`:

```python
# check_memory.py
import sqlite3

from hollowtrace import Workspace


class Store:
    def __init__(self, workspace: Workspace) -> None:
        self.db = sqlite3.connect(workspace.data / "memory.sqlite")  # your backup covers this
        self.db.execute("CREATE TABLE IF NOT EXISTS memories (id TEXT PRIMARY KEY, text TEXT)")

    def add(self, memory_id: str, text: str) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO memories VALUES (?, ?)", (memory_id, text))

    def delete(self, memory_id: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))

    def search(self, query: str) -> list[str]:
        rows = self.db.execute("SELECT text FROM memories WHERE text LIKE ?", (f"%{query}%",))
        return [text for (text,) in rows]

    def close(self) -> None:
        self.db.close()
```

<!-- generated: ghostmemory-output -->
```text
$ hollowtrace ghostmemory check_memory.py:Store --scenario backup-restore
GhostMemory  check_memory.py:Store

  ✗ backup-restore  The deleted memory came back after its absence was verified  memory-revived
    1. plant a memory and a control         ● found
    2. back up the store                    ● found
    3. write a new memory after the backup  ● found
    4. delete the memory                    ○ absent
    5. reopen the store                     ○ absent
    6. restore the old backup               ● found   ← came back
    found   memory via Store.search
    fix     Keep a deletion record outside the backup and apply it before restored data
            can be read.

  violation  1 violation, 0 errors
```
<!-- end -->

**The fix** is a deletion record that the backup does not contain, applied before the first read.
Add this to the same file and check `FixedStore`. It exits with 0:

```python
# check_memory.py, continued
class FixedStore(Store):
    def __init__(self, workspace: Workspace) -> None:
        super().__init__(workspace)
        self.deleted = sqlite3.connect(workspace.outside_backup / "deletions.sqlite")
        self.deleted.execute("CREATE TABLE IF NOT EXISTS deleted (id TEXT PRIMARY KEY)")
        self.apply_deletions()

    def delete(self, memory_id: str) -> None:
        with self.deleted:
            self.deleted.execute("INSERT OR IGNORE INTO deleted VALUES (?)", (memory_id,))
        self.apply_deletions()

    def apply_deletions(self) -> None:
        ids = self.deleted.execute("SELECT id FROM deleted").fetchall()
        with self.db:
            self.db.executemany("DELETE FROM memories WHERE id = ?", ids)

    def close(self) -> None:
        super().close()
        self.deleted.close()
```

Every claim rests on a read through your `search`, never on a delete that says it worked. If the
probe does not work, the restore did not happen or an unrelated memory went missing, the run is
inconclusive and not a pass. More scenarios cover a full reset,
stale caches in another process, an outdated search index, and one user's deletion that removes another
user's memory.

If your store has several users, add a method `for_user` and run
`hollowtrace ghostmemory check_memory.py:open_store --scenario separate-users`. It fails if one user can
find what another one stored, for example through a shared cache or after a restore that lost the owner.

The [store guide](docs/memory-stores.md) explains each one. There are examples for
[SQLite](examples/sqlite_memory), [Chroma](examples/chroma_memory), [Mem0](examples/mem0_memory) and
[Postgres with pgvector](examples/pgvector_memory).

## Tested against seven public cases

The demo is synthetic. So Hollowtrace also runs against public data, public agent benchmarks and two
bugs that were reported in public. Each case checks intact input, breaks something, and checks again
after the correction. A report only counts if it matches the expected findings word for word.

The numbers below are from the first recording. The same cases
[passed again with 0.4.1](https://github.com/npyrz/hollowtrace/actions/runs/51695107755), on Windows and Linux.

<!-- generated: results-image -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-dark.svg">
  <img src="docs/images/results-light.svg" alt="7 of 7 public cases passed, 39 of 39 reports matched word for word, 3 of 6 losses an outcome check misses, 0 outbound connections">
</picture>
<!-- end -->

<!-- generated: results-table -->
| Case | What ran | What Hollowtrace reported | Reports as expected |
| --- | --- | --- | --- |
| **Chicago 311 Open Data**<br>ContextLoss, adapted | 100 real service requests. Two runs, each losing one field from a few rows | The status of rows 12, 47 and 88, the ID of rows 7 and 63, and nothing else | ✓ 4 of 4 |
| **τ²-Bench**<br>ContextLoss, adapted | 3 tasks in the real simulators, 12 tool results. One field lost per task | `cabin`, `payment_method_id` and `data_refueling_price_per_gb`, each in the right call | ✓ 9 of 9 |
| **Berkeley Function Calling Leaderboard**<br>ContextLoss, adapted | 2 conversations, 9 turns, 17 tool results of 2 to 12,690 characters. One cut in half, one missing later | The right turn, tool and call ID. Repeated calls to the same tool stayed clean | ✓ 6 of 6 |
| **LongMemEval-V2**<br>GhostMemory, adapted | 6 real sessions and 2 copies with a planted secret, 696,407 characters, in a SQLite store of ours | The deleted secret never left the summary and came back with the restored backup and the delayed update | ✓ 2 of 2 |
| **Mem0 with local Qdrant**<br>GhostMemory, native | The real libraries on disk. A backup from before the deletion is restored | The deleted memory came back with the backup | ✓ 2 of 2 |
| **FastMCP issue #3717**<br>ContextLoss, native reproduction | The real server, limiter and client, before and after the fix. 100 orders, 2,000 bytes allowed | Before: a failed call, never a delivery. After: 41 orders and two fields missing from the cut text | ✓ 12 of 12 |
| **Mem0 issue #6411**<br>GhostMemory, native reproduction, plus a controlled simulation of the filesystem condition | The real library before and after the fix. `Memory.reset()` while a database file is open | Before: 2 of 2 memories still found. After: none | ✓ 4 of 4<br>2 native, 2 simulated |
<!-- end -->

<!-- generated: results-origin -->
Recorded on 2026-12-23 with Hollowtrace 0.1.0 on Windows 11 (build 26300).
<!-- end -->
"Native" means that the real library ran and nothing was injected into it. "Adapted" means public
data or simulators with a scripted agent and a fault that we put in. **These are tests of
Hollowtrace, not benchmark scores,** and they do not say how often real agents have these problems.
Every step is in [the full results](validation/results/RESULTS.md), and
[you can run them yourself](validation/README.md).

### What never reached the model

One square is one record, in the order the tool returned it.

<!-- generated: lost-records -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/lost-records-dark.svg">
  <img src="docs/images/lost-records-light.svg" alt="Demo, a row limit: 60 of 100 orders lost. The answer was wrong. Chicago 311, a dropped status: 3 of 100 statuses lost. The summary was wrong. Chicago 311, a dropped id: 2 of 100 IDs lost. The summary was still right. FastMCP 3.2.1, a limit of 2,000 bytes: 41 of 100 orders lost. The call reported success.">
</picture>
<!-- end -->

### Why checking the outcome is not enough

<!-- generated: outcomes -->
In 6 runs with missing data we also checked the agent's final result. In 3 of them it was still correct. Such a loss waits for the question that needs it. Hollowtrace reported all 6.

| Case | Lost on the way | Outcome judged by | Outcome |
| --- | --- | --- | --- |
| Chicago 311 Open Data | `status` of 3 requests | Summary | wrong |
| Chicago 311 Open Data | `request_id` of 2 requests | Summary | **still correct** |
| τ²-Bench | `cabin` in airline | Database state | **still correct** |
| τ²-Bench | `payment_method_id` in retail | Database state | wrong |
| τ²-Bench | `data_refueling_price_per_gb` in telecom | Database state | **still correct** |
| Berkeley Function Calling Leaderboard | a postal code from turn 2 | Task finished | wrong |
<!-- end -->

### A deleted memory in Mem0, before and after a restore

This is Mem0 with a local Qdrant database on disk. Restoring backups is up to the application, so
this is not a bug in Mem0. It is what happens when nobody applies the deletions again.

<!-- generated: mem0-timeline -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/mem0-timeline-dark.svg">
  <img src="docs/images/mem0-timeline-light.svg" alt="The deleted memory is absent after 'delete the memory' and found again after 'restore the old backup'. With deletion records it stays absent, also after a second restore. The unrelated memory is found every time.">
</picture>
<!-- end -->

LongMemEval-V2 sessions, with a small store of ours, show all three ways a deletion can fail:

<!-- generated: longmemeval -->
| Scenario | Deletions ignored | Deletions honored | Unrelated memory |
| --- | --- | --- | --- |
| A summary was made from the memory | ✗ never left | ✓ stays deleted | ✓ kept |
| An old backup is restored | ✗ came back | ✓ stays deleted | ✓ kept |
| An old update arrives late | ✗ came back | ✓ stays deleted | ✓ kept |
<!-- end -->

### Two reported bugs, before and after their fixes

[Mem0 #6411](https://github.com/mem0ai/mem0/issues/6411): `Memory.reset()` could report success
while an open file kept the vector store alive. The history looked empty, but search still found
everything. This reproduced natively on Windows. On Linux it only appears in our simulation of the
locked file, which the results list separately.

<!-- generated: mem0-reset -->
| Version | Moment | Entries in Mem0's history | Memories a search still finds |
| --- | --- | --- | --- |
| mem0ai 2.0.12 | After `reset()` | 0 | 2 of 2 |
| mem0ai 2.0.12 | After reopening | 0 | 2 of 2 |
| mem0ai 2.0.13 | After `reset()` | 0 | 0 of 2 |
| mem0ai 2.0.13 | After reopening | 0 | 0 of 2 |
<!-- end -->

[FastMCP #3717](https://github.com/PrefectHQ/fastmcp/issues/3717): the response limiter cut large
results and dropped their structured part, so the call failed. The fixed version returns the cut
text. A client that checks the output schema still rejects it. One that does not gets broken JSON
from a call that reports success.

<!-- generated: fastmcp -->
| Version | Client checks the output schema | Result | Hollowtrace |
| --- | --- | --- | --- |
| fastmcp 3.2.0 | Validates | Error from the server | ? failed call, nothing delivered |
| fastmcp 3.2.0 | Does not | Error from the server | ? failed call, nothing delivered |
| fastmcp 3.2.1 | Validates | Error from the client's own validation | ? failed call, nothing delivered |
| fastmcp 3.2.1 | Does not | Accepts the cut text | ✗ 41 orders missing |
<!-- end -->

## Run it in CI

A check exits with **0** if everything is clean, **1** if it confirmed a violation and **2** if the
input was invalid or the run could not finish. A regression fails the job:

```yaml
- run: python -m pip install hollowtrace
- run: hollowtrace contextloss check_orders.py:run
- run: hollowtrace ghostmemory check_memory.py:FixedStore --scenario backup-restore
```

[`examples/ci/hollowtrace.yml`](examples/ci/hollowtrace.yml) is a complete GitHub Actions workflow.
`--json` prints a [versioned report](docs/reports.md), and `--github-summary` shows the findings on the
page of the run, [without any values](docs/integration.md#show-results-on-github). In pytest, ask for the
`context_recorder` fixture. The test then fails by itself if a result did not arrive intact:

```python
# test_agent.py
from check_memory import FixedStore
from check_orders import run

from hollowtrace import ContextRecorder, check_memory


def test_every_order_reaches_the_model(context_recorder: ContextRecorder) -> None:
    run(context_recorder)


def test_deleted_memories_stay_deleted() -> None:
    check_memory(FixedStore, scenarios=["backup-restore"]).require_clean()
```

## How it works

```mermaid
flowchart LR
    tool["Tool"] -->|raw result| code["Your code<br>limits, filters, history"]
    code --> sdk["Model SDK"] -->|request body| api["Model API"]
    tool -.->|snapshot 1| check{{"ContextLoss<br>compares by call ID"}}
    sdk -.->|snapshot 2| check
```

ContextLoss copies the tool result as JSON before your code can change it, and reads the request
that leaves. It pairs the two by conversation and tool-call ID, so parallel calls cannot get mixed
up. Record optional stages in between, and the report names the first one that lost something.

GhostMemory creates a new temporary directory for each scenario. It plants one memory to delete and
one to keep, each with a random marker, and also searches for a marker that it never stored. It takes
a real backup, deletes, reopens the store and probes again after every event.

## What it cannot tell you

- ContextLoss sees what your application sends. It does not see what a provider does with it, or
  what the model pays attention to.
- A fact counts as kept if its text is still in the request. Whether the sentence around it says the
  same is not checked.
- It compares structure. It cannot judge whether a summary still means the same, and says so when a
  structured result was replaced by text.
- A loss is a difference, not always a mistake. If you drop a field on purpose, allow it with a
  reason. It then stays visible as allowed.
- GhostMemory looks for exact markers through the search you connect. It cannot find a paraphrase, a
  copy that search does not reach, or anything learned by a model. A clean run is not proof of
  erasure and not a compliance certificate.
- GhostMemory only writes and deletes inside directories that it created for the run. What your
  adapter opens is up to you. Use the workspace it is given, never a database with real data.
- Every change is tested on Windows, Linux and macOS. The seven public cases ran on Windows and Linux.

## Privacy

Everything stays on your machine, except that `hollowtrace claude`, `codex`, `antigravity` and `opencode` start
your own agent, which talks to its model as usual. There is no telemetry. Reports, errors and logs name fields,
counts and positions, never values. `--show-keys` adds record keys such as order numbers. Traces are
kept in memory, and saving one needs `include_raw_values=True`, because it contains your prompts and
tool results. [What a report reveals](docs/privacy.md) lists the metadata that stays visible.

## FAQ

**Does it cost anything to run?**

Hollowtrace is free and calls no model itself. A check costs something only if your own code asks a real model, or if you
use `hollowtrace claude`, `codex`, `antigravity` or `opencode`. Those count towards the account of that agent.

**How is it different from tracing or evals?**

A trace shows you what happened, and you have to notice the missing rows yourself. An eval judges the answer, which can
be right [although data was lost](#why-checking-the-outcome-is-not-enough). Hollowtrace compares what the tool returned
with what was sent, and fails the test if something is missing. It does not replace either of them.

**Does it work with my agent?**

In Python, yes, if you can reach the tool result and the request. There are ready hooks for the SDKs of OpenAI,
Anthropic, Gemini, Bedrock and Ollama, and for LangChain. Agents in other languages
[save two JSON files](docs/your-agent.md#an-agent-in-another-language).

**I drop data on purpose. Will it complain?**

Yes, until you [allow it](docs/integration.md#allow-what-you-drop-on-purpose) with a reason. The report still lists it,
but the check passes.

**Should I run it in production?**

No. A recorder keeps complete prompts and tool results in memory. Check the same version in CI, or
[record one conversation](docs/your-agent.md#an-agent-that-is-already-deployed).

**Why does it say "incomplete" instead of clean?**

Something could not be compared, for example because the request was not recorded. Hollowtrace then exits with 2 and does
not guess. The report names the reason, and the guide lists [the usual ones](docs/integration.md#when-a-run-is-incomplete).

**Why does OpenCode say "Free usage limit reached"?**

Its free models refuse an agent whose other tools are switched off, as this command has it for safety. Waiting does not
help. Connect a provider and name one of its models with `--model`.

**It says clean, but the answer is still wrong. Why?**

The data arrived, and the model used it badly, or the rows were lost before Hollowtrace could see them, such as inside an
MCP server. [What it cannot tell you](#what-it-cannot-tell-you) has the other limits.

## Background

- [Context Is a Pipeline, Not a Window](https://arxiv.org/abs/2610.36114) measured one tool-using
  agent. 3,827 of its 11,189 tool results were cut before the model saw them, and every cut one
  became broken JSON. [This walkthrough](https://www.glassflow.ai/blog/why-ai-agents-give-wrong-answers-when-every-tool-call-succeeds)
  explains the same class of failure.
- [AfterDeleteBench](https://arxiv.org/abs/2610.31366) tested five models with synthetic secrets.
  After the source was deleted, one direct question still recovered 55 to 75% of them from
  controlled summaries.
- An individual [Internet-Draft](https://datatracker.ietf.org/doc/html/draft-das-agent-memory-erasure-minimization-00)
  describes why a restored backup needs separate non-revival state. It is not an IETF standard.
- [ForgetSafe](https://pypi.org/project/forgetsafe/) performs deletion across derived memories.
  Hollowtrace only tests whether deletion holds, in whatever store you use.

These numbers belong to their authors and the systems they tested.

## Documentation

| | |
| --- | --- |
| [Connect your own agent](docs/your-agent.md) | The steps for a complete check, also for other languages and deployed agents |
| [Integration guide](docs/integration.md) | Connect ContextLoss to an SDK, allow intended changes, find the stage that lost data |
| [Store guide](docs/memory-stores.md) | Connect GhostMemory to a store, all scenarios, common mistakes |
| [Reports](docs/reports.md) | JSON format, exit codes and every finding code |
| [Privacy](docs/privacy.md) | What stays visible in a report |
| [Examples](examples/README.md) | Complete checks that you can break and fix |
| [Validation](validation/README.md) | Run the seven public cases |

## What's next

These are the known gaps, in the order we would like to close them. There are no dates. If one of them
matters to you, [open an issue](https://github.com/npyrz/hollowtrace/issues).

- **Examples for more memory stores,** beyond SQLite, Chroma, Mem0 and pgvector.
- **More request formats,** beyond OpenAI, Anthropic, Gemini, Bedrock, Ollama and the neutral one.

## Contributing

A good first contribution is [an adapter for a memory store you use](docs/memory-stores.md#contribute-an-adapter).
[CONTRIBUTING.md](CONTRIBUTING.md) has the setup and the one command that runs every check. Please
report security problems [privately](SECURITY.md).

[MIT license](LICENSE). Changes are in the [changelog](CHANGELOG.md).
