# Connect ContextLoss to your agent

ContextLoss needs two snapshots of every tool call: the raw result, and the model request that
follows it. This page shows where to take them. If you are new here, start with
[Connect your own agent](your-agent.md), which has the steps for a complete check.

- [Record the raw result](#record-the-raw-result): [with a wrapper](#with-a-wrapper), [by hand](#by-hand)
- [Record the request](#record-the-request): [OpenAI](#openai), [Anthropic](#anthropic),
  [Gemini](#gemini), [Amazon Bedrock](#amazon-bedrock), [Ollama](#ollama), [other providers](#other-providers)
- [Claude Code](#claude-code): [with one command](#with-one-command), [with your own script](#with-your-own-script)
- [Codex, Antigravity and OpenCode](#codex-antigravity-and-opencode): [how far each one can see](#how-far-each-one-can-see)
- [LangChain and LangGraph](#langchain-and-langgraph)
- [Several conversations at once](#several-conversations-at-once)
- [Find the stage that lost data](#find-the-stage-that-lost-data)
- [Allow what you drop on purpose](#allow-what-you-drop-on-purpose)
- [Match records by key](#match-records-by-key)
- [Long conversations](#long-conversations): [facts that must survive a summary](#facts-that-must-survive-a-summary)
- [Run the check](#run-the-check)
- [Show results on GitHub](#show-results-on-github)
- [When a run is incomplete](#when-a-run-is-incomplete)

## Record the raw result

### With a wrapper

Wrap the function that does the work. It needs no call ID:

```python
# wrapped_check.py
import json

from hollowtrace import ContextRecorder


def run(recorder: ContextRecorder) -> None:
    @recorder.tool
    def list_orders(region: str) -> list[dict]:
        return [{"order_id": n, "region": region} for n in range(1, 101)]

    function = {"name": "list_orders", "arguments": '{"region": "EU"}'}  # chosen by the model
    content = json.dumps(list_orders(**json.loads(function["arguments"])))
    messages = [
        {"role": "assistant", "tool_calls": [{"id": "call_1", "function": function}]},
        {"role": "tool", "tool_call_id": "call_1", "content": content},
    ]
    recorder.request({"messages": messages})
```

An existing function works too: `agent = Agent(tools=[recorder.tool(list_orders)])`. The wrapper keeps the
name, the signature and `async`, returns what the function returns and lets exceptions through.

The model's calls come back in the next request with their IDs, names and arguments, whether the
reply was streamed or not. The check uses them to find the call that each run belongs to:

- **The name** must be the one the model knows. If the function is called something else, use
  `@recorder.tool(name="list_orders")`.
- **The arguments** should have the names that the model uses. If they arrived changed, the result decides
  which call it was, and the change is reported. See [Check the arguments](#check-the-arguments).
- **Identical calls** are told apart by their results. If two of them returned different data and
  both arrived changed, nobody can say which is which, and the run is incomplete.
- **If the provider keeps the history**, as with `previous_response_id`, the request has outputs
  without calls. Pass each reply as well: `recorder.reply(response.model_dump())`. For a streamed one,
  use the final response that the SDK puts together.

### Check the arguments

With a wrapper, the same run also compares the arguments that the model gave with those that the function
received. This is ActionLoss. There is nothing to switch on.

| What happened | Result |
| --- | --- |
| An argument, a field in it or an item of a list did not arrive | `missing-argument` |
| It arrived with another value, for example cut to a limit | `changed-argument` |
| The value arrived under another name, or could not be recorded | `unclear-argument`, and the run is incomplete |
| Only its type changed: `"5"` to `5`, a text to a date, enum or path | No loss |
| `null` was left out, or a value that is the function's default | No loss |
| Your application added arguments, or a schema filled in defaults | No loss |

A function may also take all arguments as one object, such as a Pydantic model. Upper and lower case are not
told apart.

The check only sees as much as you record:

- **Wrap the function that does the work.** A wrapper further out does not see what is lost behind it. In
  LangChain, that is the function inside the tool, because LangChain drops arguments that the tool's schema
  does not have.
- **If your code changes the model's message**, the next request has the changed call, and the check cannot
  know. This can happen with SDKs that hand over the arguments as an object. Record the reply right away with
  `recorder.reply(response.model_dump())`. It takes precedence over the request.
- **Not compared:** results that you record by hand or only with the LangChain callback, calls of providers
  without call IDs, and calls for which no wrapped tool ran.
- If both the arguments and the result changed on the way, nothing proves which call the run belongs to. The
  same goes for one of several parallel calls if none of its arguments arrived. The run is then incomplete with
  `unmatched-run`.

Rules work as they do for results:

```toml
[[contextloss.allow]]
path = "limit"
code = "changed-argument"
tool = "search_orders"
replacement = 100
reason = "We never return more than 100 rows, and the result says so"
```

### By hand

If you have the call ID, or the wrapper cannot match your calls, use `recorder.tool_result`. Call it as
early as you can, before anything filters or changes the value:

```python
result = recorder.tool_result(call.id, list_orders(**arguments), tool="list_orders")
```

It returns the value unchanged. Like the wrapper, it copies the value as JSON right away, so later
changes to the same object do not matter. Pydantic models, dataclasses, dates, enums, UUIDs, decimals and sets are converted.
For anything else pass `ContextRecorder(to_json=your_function)`.

If a tool returned a value but the call then failed on its way to your application, say so with
`recorder.call_failed(call.id, tool="list_orders")`. The report then calls it a failed call, and not
a lost delivery.

Your application code does not need to import Hollowtrace. In
[`examples/openai_agent`](../examples/openai_agent) the agent accepts a plain callback, and only the
check passes the recorder in.

## Record the request

### OpenAI

Give the SDK an HTTP client with a request hook. It works for Chat Completions and Responses, and it
sees the exact bytes the SDK is about to send:

```python
from openai import DefaultHttpxClient, OpenAI

http = DefaultHttpxClient(event_hooks={"request": [recorder.on_http_request]})
client = OpenAI(http_client=http)
```

For `AsyncOpenAI`, use `DefaultAsyncHttpxClient` and `recorder.on_async_http_request`.

To run offline, add `transport=httpx2.MockTransport(answer)`, where `answer` returns a prepared
response. [`check_context.py`](../examples/openai_agent/check_context.py) does this.

### Anthropic

```python
from anthropic import Anthropic, DefaultHttpxClient

http = DefaultHttpxClient(event_hooks={"request": [recorder.on_http_request]})
client = Anthropic(http_client=http)
```

The SDK's tool runner and `client.beta.messages.thread` use
[message threads](https://platform.claude.com/docs/en/build-with-claude/message-threads): after the first
request they send only new messages, without the model's calls. If you wrap your tools, record each reply
too, with `recorder.reply(message.model_dump(mode="json"))`. If you record results by call ID, there is
nothing to add.

The same hook works for every SDK that accepts an `httpx` or `httpx2` client and sends one of these
request formats. The test suite covers the OpenAI, Anthropic, Gemini and Ollama SDKs.

### Gemini

The SDK creates its own HTTP client, so pass the hook in its options:

```python
from google import genai
from google.genai import types

options = types.HttpOptions(
    client_args={"event_hooks": {"request": [recorder.on_http_request]}},
    async_client_args={"event_hooks": {"request": [recorder.on_async_http_request]}},
)
client = genai.Client(http_options=options)
```

Record each result under the ID of its call: `recorder.tool_result(call.id, result, tool=call.name)`.

- Gemini only accepts objects, so a list travels as `{"result": [...]}`. Such a wrapper is not reported.
- `types.Part.from_function_response` leaves the ID out. Hollowtrace then matches by function name if
  there was one call of that name. With several, or if the call itself has no ID, the run is
  incomplete. Set the ID with `types.FunctionResponse(id=call.id, ...)`, or record the
  [neutral form](#other-providers).
- If you installed `aiohttp`, the SDK may use it for async calls, and the hook does not see those.

### Amazon Bedrock

`boto3` has its own HTTP client. Register the recorder with its events instead:

```python
client = boto3.client("bedrock-runtime")
client.meta.events.register("before-send.bedrock-runtime", recorder.on_aws_request)
```

This reads `converse` and `converse_stream`, and `invoke_model` if the body has one of the formats on
this page, as Claude models do. A list that you send as `{"json": {"orders": [...]}}` is compared
without that wrapper.

### Ollama

```python
client = ollama.Client(event_hooks={"request": [recorder.on_http_request]})
```

For `AsyncClient`, use `recorder.on_async_http_request`. Ollama's Python client has no call IDs. Choose
any unique ID, and make sure that `tool` is the name that you send as `tool_name`:

```python
recorder.tool_result("call 1", result, tool=call.function.name)
```

Results are then matched by tool name and content. If several results of the same tool changed in one
request, nobody can say which is which, and the run is incomplete. To avoid that,
use the OpenAI-compatible API, which has IDs.

### Other providers

Pass the request body yourself. If its format is not one of the above, list the tool outputs in this
neutral form:

```python
# other_provider.py
from hollowtrace import ContextRecorder


def run(recorder: ContextRecorder) -> None:
    recorder.tool_result("call_1", {"total": 100, "status": "open"}, tool="count_requests")
    sent = '{"total": 100, "status": "open"}'  # the text your code really sends
    recorder.request({"tool_outputs": [{"call_id": "call_1", "content": sent}]})
```

## Claude Code

### With one command

Try your own MCP server without writing code. Run this in the root folder of your project:

```bash
hollowtrace claude "How many orders are open?" --mcp shop
hollowtrace claude "How many orders are open?" --tool list_orders -- python server.py
```

The first form takes a server from `.mcp.json`, or one that you added with `claude mcp add`. The second starts
the command after `--`. Hollowtrace puts a small proxy between Claude Code and the server, asks your question
once, and compares each result that the server returned with what the next model request carried.

- **It asks a real model** through the Claude Code that is installed here, and counts towards your
  subscription or API key. The default model is `haiku`. `--model` changes it.
- **Your tools really run.** Without `--tool`, Claude may only use the ones that the server marks with
  `readOnlyHint`. The server decides that, so name the tools yourself if you do not trust it. Claude has none
  of its built-in tools and cannot use your browser. Your settings and `CLAUDE.md` are not loaded.
- **It cannot see what gets lost inside the server.** If a query stops at 20 rows, the server returns 20,
  and 20 arrive. Clean then means that Claude Code passed everything on. To check the server as well,
  record the raw result there, as described [below](#with-your-own-script).
- The usual finding is a result that is too large. Claude Code then gives the model only a preview.
- If a result has structured data and a text, Claude Code gives the model only the structured data. If the text
  says something else, the command mentions it.
- The arguments of the calls are not compared. [ActionLoss](#check-the-arguments) needs the wrapper.
- Claude Code asks before it uses a server from `.mcp.json` for the first time. This command does not, because you
  name the server. Look at the file first if you did not write it.
- Servers behind a URL and servers from plugins are not supported. `.mcp.json` is only read in the current
  folder.

The answer of Claude and the messages of the server go to stderr. The options for rules, keys and output are
those of `hollowtrace contextloss`. This was tested with Claude Code 2.1.358.

### With your own script

Claude Code can write every request it sends to a folder. So you can check what its model received from
your MCP server, with the login it already has. A Claude subscription is enough. If `ANTHROPIC_API_KEY`
is set, Claude Code may use that key and its billing instead.

[`examples/claude_code`](../examples/claude_code) does the whole thing. To use it for your own server,
copy `check_claude.py` and change the question, the server and the tool names. It works like this:

1. **Save the requests.** Three environment variables do it, in Claude Code 2.1.274 or newer:

   ```bash
   export CLAUDE_CODE_ENABLE_TELEMETRY=1
   export OTEL_LOGS_EXPORTER=none
   export OTEL_LOG_RAW_API_BODIES=file:/path/to/an/empty/folder
   ```

   With `none`, no log is sent anywhere. The files hold the whole conversation, including the system prompt
   and account details. Keep them out of version control. The example uses a temporary folder and deletes it.
2. **Save the raw results** in your MCP server, before anything filters or shortens them.
3. **Replay both** into a recorder, in the order of `index.jsonl` in that folder: the request, the reply,
   then the results of the tools that it called. The model knows a tool as `mcp__<server>__<tool>`.

Good to know:

- Claude Code saves a very large result to a file and gives the model only a preview. That is reported as a
  loss, because the model did not receive the rest. It may still read the file with its own tools.
- Outputs of its built-in tools, such as `Read`, have no raw result. The example turns those tools off. If
  you need them, pass `--ignore-uncaptured`.
- A model may answer differently each time. The check compares data, not answers, but if the model does not
  call your tool, there is nothing to compare. In CI, prefer a scripted model such as the one in
  [`examples/openai_agent`](../examples/openai_agent).

## Codex, Antigravity and OpenCode

There is a command for each of them. They work like [`hollowtrace claude`](#with-one-command):

```bash
hollowtrace codex "How many orders are open?" --mcp shop
hollowtrace antigravity "How many orders are open?" --mcp shop
hollowtrace opencode "How many orders are open?" --tool list_orders -- python server.py
```

`--mcp` finds servers that a command starts, in the settings of that agent:

| Agent | Where `--mcp` looks | Tested with |
| --- | --- | --- |
| Codex | `.codex/config.toml` in this folder, then `~/.codex/config.toml` | 0.180.0 |
| Antigravity | `.agents/mcp_config.json` in this folder, then `~/.gemini/config/mcp_config.json` | 1.6.4 |
| OpenCode | `opencode.json` or `opencode.jsonc` in `.opencode` or in this folder, then in `~/.config/opencode` | 2.6.7. Version 1 does not work |

### How far each one can see

| Agent | What is compared with the result of the server | Clean means |
| --- | --- | --- |
| Claude Code, OpenCode | The request to the model | The model got everything |
| Codex | What the model's script received, and what Codex passed on of its output | The script got everything, and Codex cut nothing |
| Antigravity | What Antigravity received from the tool | Antigravity got everything. Its model requests are not visible |

**Codex** lets the model write a script that calls your tool. The model then reads only what the script prints.

- If the script prints the whole result and Codex cuts it, that is a loss. In our runs that happened at about
  10,000 tokens, or 12,000 if the model asked for more.
- If the script prints less, such as a count, or asks for a lower limit, that is a choice of the model. The run is
  clean, with the note `script-chose`.
- If Codex cuts something else that the script printed, nobody can say what was in it. The run is incomplete.
- The command reads a recording that Codex writes when `CODEX_ROLLOUT_TRACE_ROOT` is set. OpenAI does not
  document it, so a new version can change it. If the format changes, the run is incomplete. If only the words that
  mark a cut change, a cut can look like a choice of the script. So look twice at `script-chose` after an update.

**Antigravity** saves a large result to a file and gives the model only the path. That is reported as a loss.
Outside of this check, the model may open the file, in parts.

**OpenCode** cuts the middle out of a large result, by default at about 50 KB. It also has scripts like those of Codex,
and uses them by default. The command turns them off for this one server, because only then the request shows the
result. A note in the report says so.

OpenCode's own **free models do not work** with this command. They refuse an agent whose other tools are switched
off, and say "Free usage limit reached". Connect a provider and name one of its models with `--model`. The comparison
itself was tested with two free models and OpenCode's standard agent, in a script of ours: three whole results were
clean, and one that OpenCode had cut was a loss.

### What they may do

- **Your tools really run**, but only the ones that you name with `--tool`, or that the server marks as read-only.
  The proxy in front of the server refuses all others.
- **Other tools are switched off** as far as the agent allows it: shell, files, web, connected apps. In Codex, some
  harmless ones stay, and its sandbox is read-only. OpenCode and Antigravity still load your own settings, so your
  other MCP servers may start, but the model cannot use their tools.
- **They run in an empty folder**, not in your project. The MCP server runs in your project.
- **The conversation is deleted** at the end. [Privacy](privacy.md#commands-that-start-a-coding-agent) says what can stay.
- Without `--model`, the agent chooses the model. Codex runs without your `config.toml`, so its own default counts, and
  providers that you added there do not work.
- If a result has structured data and a text, Antigravity and OpenCode give the model only the text. If they say
  different things, the command mentions it. In Codex, the script receives both.

### With a script of your own

[`examples/coding_agents`](../examples/coding_agents) does the first half for Codex and Antigravity in one Python file.
It saves the raw result inside the MCP server, so it also finds rows that get lost there. Copy
`check_agents.py` and change the question, the server and the tool names. It compares what the agent
printed as the result of the tool, so clean only means that the agent received everything:

| Agent | Events | Where the output of the tool is |
| --- | --- | --- |
| Codex | `codex exec --json` | `result.content` of a completed `mcp_tool_call` |
| Antigravity | `agy --output-format stream-json --print` | `tool_info.output` of a `call_mcp_tool` step. A very large result has none, and the run is incomplete |

## LangChain and LangGraph

One callback records both sides. Your tools and your model stay as they are, whichever provider you use:

```python
from hollowtrace.langchain import ContextCallback


def test_the_agent_sees_every_order(context_recorder):
    agent.invoke(question, {"callbacks": [ContextCallback(context_recorder)]})
```

It works with `invoke`, `stream` and their async versions, with parallel calls, and in any chain or graph
that calls tools with a tool call.

- **What it compares.** The result as the tool gave it to LangChain, and the messages as the model class
  got them. So it finds what middleware, reducers and your own nodes drop in between.
- **What it does not see.** Rows that a tool leaves out itself, before it returns, and changes that the
  model class makes when it builds the HTTP request. For the first, wrap the function inside the tool
  with [`recorder.tool`](#with-a-wrapper), under the tool's name and with its arguments. For the second, attach the
  [HTTP hook](#record-the-request) to the model and pass `ContextCallback(recorder, requests=False)`.
- **Conversations** are told apart by LangGraph's `thread_id`. An open `recorder.trace(...)` block takes
  precedence.
- A tool that you call with plain arguments has no call ID and is not recorded. The run is then
  incomplete, not clean.

## Several conversations at once

Call IDs only need to be unique within one conversation. Give each conversation its own trace ID.
The block works across `await` and for tasks that you start inside it:

```python
with recorder.trace(f"customer-{number}"):
    await answer(question)
```

Threads do not inherit it. Open the block inside each thread, so that the request hook sees it too. If
you record requests yourself, you can pass `trace_id=` to each method instead.

## Find the stage that lost data

With only the two endpoints, a report can say that something disappeared between them, but not where.
It does not guess. Record stages in between, and it names the first one that lost something:

```python
# staged_check.py
import json

from hollowtrace import ContextRecorder


def run(recorder: ContextRecorder) -> None:
    orders = [{"order_id": n, "status": "shipped"} for n in range(1, 101)]
    recorder.tool_result("call_1", orders, tool="list_orders")
    renamed = [{"order_id": o["order_id"], "status": o["status"]} for o in orders]
    recorder.stage("select fields", "call_1", renamed)
    recorder.stage("limit rows", "call_1", renamed[:40])
    content = json.dumps(renamed[:40])
    recorder.request({"tool_outputs": [{"call_id": "call_1", "content": content}]})
```

The finding then says `lost    after stage select fields, in stage limit rows`.

## Allow what you drop on purpose

Put the exceptions in a TOML file, or in a `ContextPolicy`. Each one names a single place and needs a
reason:

```toml
# hollowtrace.toml
[contextloss.keys]
orders = "order_id"

[[contextloss.allow]]
path = "orders[*].carrier_note"
reason = "Internal note, the model has no use for it"

[[contextloss.allow]]
path = "orders[*].email"
code = "changed-value"
replacement = "[REDACTED]"
reason = "Customers' addresses must not leave our systems"

[[contextloss.allow]]
path = "orders[*]"
code = "missing-record"
tool = "search_orders"
limit = 10
reason = "Search results after the 90th are never useful"
```

Allowed differences stay visible in every report. They only stop counting as violations. The rules
are narrow on purpose:

- `code` defaults to `missing-field`. You can also allow `missing-record`, `changed-value`,
  `changed-type`, `unexpected-field`, `unexpected-record`, and for
  [arguments](#check-the-arguments) `missing-argument` and `changed-argument`.
- Changed values are only allowed with the exact `replacement`. Anything else still counts.
- Missing records need a selector such as `orders[order_id=12]` or a `limit`.
- There is no recursive wildcard. A rule that matched nothing is listed, so you can delete it.

For one field, `--allow 'orders[*].carrier_note'` does the same without a file.

## Match records by key

Lists are compared as a whole first, so an intact or reordered list needs no key. If records changed
or went missing, a key decides which is which. Hollowtrace tries common names such as `id` on its
own. Name yours if it is different or if it consists of several fields:

```toml
[contextloss.keys]
orders = "order_id"
"orders[*].lines" = ["sku", "warehouse"]
```

On the command line this is `--key orders=order_id`. If records cannot be told apart, the run is
incomplete, because any pairing would be a guess.

## Long conversations

A tool result is usually sent again with every later request. `history` decides how long it must
stay complete:

| Setting | Meaning |
| --- | --- |
| `paired` (default) | While the tool call is in the request, its result must be too. Dropping both together is noted but allowed |
| `all` | Every later request must carry every earlier result |
| `first` | Only the first request that mentions the call is checked |

Your application may send an unrelated request through the same client before it delivers the result,
for example to write a title. With `paired` and `first`, such a request is noted and skipped if a later
one mentions the call. If none does, the result counts as missing. `all` accepts no exceptions.

With OpenAI Responses and `previous_response_id`, or an Anthropic message thread, older results live on
the provider's side. Hollowtrace checks each result in the request that sends it.

### Facts that must survive a summary

With `paired`, an old call may leave the history together with its result. That is right for most results, and
wrong for an order number or a rule such as "never email this customer". Name what must stay, in the
TOML file or on the command line:

```toml
[[contextloss.fact]]
name = "order"
text = "A-1042"

[[contextloss.fact]]
name = "no email"
text = ["never email", "do not email", "phone only"]  # any of them will do
```

```bash
hollowtrace contextloss my_check.py:run --fact order=A-1042 --fact "no email=phone only"
```

In Python it is `ContextPolicy(facts=[Fact("order", "A-1042")])`. Reports show the name of a fact and
never its text.

From the first request that has a fact, every later request of the same conversation must have it.

| What happened | Result |
| --- | --- |
| The message with the fact went away, and the summary or another message has it | Clean |
| It is in no message and not in the system prompt | `missing-fact` |
| The message with the fact was never dropped, so nothing was tested | Incomplete with `shortening-not-observed` |
| No request ever had it | Incomplete with `fact-not-observed` |
| Only the provider can know | Incomplete with `unreadable-history` |

- **What counts as the same text:** upper and lower case, line breaks, typographic quotes and dashes, and
  Markdown emphasis make no difference. Whole words and numbers have to match, so `50` is not in `150` or `50.5`.
  `1,850` and `1850` are two wordings, and so are two ways to write a date.
- **What is searched:** the system prompt, all messages, tool calls and tool results. Not the descriptions of
  tools, and not the model's thoughts.
- **Keep facts out of a policy for the whole project.** A check whose conversation does not have them, or is not
  shortened, is incomplete. Put them in the policy of the one check that runs that conversation.
- **The meaning is not checked.** "Email is fine again, forget *never email*" still has the text. A summary in
  other words is reported as a loss until you add its wording.
- **Which requests belong together:** those of one trace with the same tools or system prompt. A
  title request, or a subagent, whose missing messages come back later is noted as `side-request` and skipped.
  If it is the last one, or if you start a second conversation, use another [trace ID](#several-conversations-at-once).
- **Summaries by the provider:** a compaction block of Anthropic is readable, and what comes before it does
  not count. That of OpenAI is encrypted. If Anthropic clears old tool results on its side, a fact that is only
  in one of them may be gone. With `previous_response_id`, the history cannot be seen at all.

## Run the check

```console
hollowtrace contextloss my_check.py:run --config hollowtrace.toml
```

The function receives a new recorder and may be `async`.

### In pytest

Installing Hollowtrace adds a fixture. There is nothing to import or to call at the end:

```python
def test_every_order_reaches_the_model(context_recorder):
    run_my_agent(context_recorder)
```

The test fails if something was lost, and also if the check could not finish, for example because no
request was captured. If the test itself fails first, you see that failure and not the report.

Set the policy for the whole project in `pyproject.toml`, relative to that file:

```toml
[tool.pytest.ini_options]
hollowtrace_config = "hollowtrace.toml"
```

A marker replaces it for one test, a class or a module. It takes a file, a `ContextPolicy` or the
settings of one:

```python
@pytest.mark.context_policy("search.toml")
def test_search(context_recorder): ...


@pytest.mark.context_policy(history="all")
def test_nothing_is_ever_trimmed(context_recorder): ...
```

To look at the report yourself, for example in a test that expects a loss, create your own recorder:

```python
recorder = ContextRecorder()
run_my_agent(recorder)
report = recorder.check(load_policy(Path("hollowtrace.toml")))
```

`load_policy` comes from `hollowtrace.contextloss`, and `report.require_clean()` raises if the report
is not clean.

To check a conversation later, save it with
`recorder.save("run.trace.jsonl", include_raw_values=True)` and run
`hollowtrace contextloss run.trace.jsonl`. The file contains complete prompts and tool results. Keep
it as safe as the data in it. If you have a result and a request as two JSON files, use
`hollowtrace contextloss --result result.json --request request.json`.

## Show results on GitHub

In GitHub Actions, add `--github-summary` to either command. The findings then appear on the page of the
run, and as an annotation next to the pull request's checks:

```yaml
- run: hollowtrace contextloss my_check.py:run --github-summary
- run: hollowtrace ghostmemory check_memory.py:open_store --github-summary
```

For tests with `context_recorder`, use `pytest --hollowtrace-github-summary`. It adds every failed check to
the page, but no annotation. If you call `recorder.check()` or `check_memory()` in a script of your own,
pass the report to `hollowtrace.github.write_summary`.

In a public repository, everyone can read that page. It names tools, fields, stages, tests and files, says how
many records are affected, and holds no values. Compared with the log, it also leaves out trace IDs, call
IDs, test parameters and anything quoted from a policy, and `--show-keys` does not change it. Outside of
GitHub Actions the option has no effect.

## When a run is incomplete

Exit code 2 means that Hollowtrace cannot say whether anything was lost. The report names the
reason and what to change. The usual ones:

| Code | Usual cause |
| --- | --- |
| `not-delivered` | The request went through a client without the hook, or under another trace ID |
| `uncaptured-result` | A tool result was sent that nobody recorded. Record it, or pass `--ignore-uncaptured` |
| `unmatched-run` | A wrapped tool has another name than in the model's call, or its arguments and its result both changed. See [With a wrapper](#with-a-wrapper) |
| `unrecognized-request` | The provider uses another format. Record the [neutral form](#other-providers) |
| `unlabelled-output` | The provider sends no call IDs, and the tool name and content did not settle it. See [Ollama](#ollama) |
| `ambiguous-call` | Two conversations share a trace ID, or a call ID was used twice |
| `ambiguous-records` | Records changed and have no usable key. Add `--key` |

[Reports](reports.md) lists every code.
