# Connect your own agent

Hollowtrace is a test tool. You do not deploy it with your agent, and there is no server or account. You
install it where your tests run, let the agent answer one question, and compare what its tools returned
with what your code sent to the model.

- [Which way fits](#which-way-fits)
- [A Python agent, step by step](#a-python-agent-step-by-step)
- [An agent in another language](#an-agent-in-another-language)
- [An agent that is already deployed](#an-agent-that-is-already-deployed)
- [Your tools behind an MCP server](#your-tools-behind-an-mcp-server)

## Which way fits

| Your agent | What to do |
| --- | --- |
| Python with the SDK of OpenAI, Anthropic, Gemini, Bedrock or Ollama | Wrap the tools and attach a [hook to the SDK](integration.md#record-the-request) |
| Python with LangChain or LangGraph | Pass [one callback](integration.md#langchain-and-langgraph) |
| Python with a client or a loop of your own | [Step by step](#a-python-agent-step-by-step) |
| TypeScript, Go or anything else | [Save two JSON files](#an-agent-in-another-language) |
| Claude Code, Codex, Antigravity or OpenCode with your MCP server | [One command](#your-tools-behind-an-mcp-server), no code |

## A Python agent, step by step

### 1. Install it for your tests

```bash
pip install hollowtrace
```

### 2. Make the two ends replaceable

A check has to see what a tool returned and what is sent to the model. So the agent must accept its tools and
the function that sends a request, or the SDK client, from outside. Many agents already do, for their tests. This
one has a mistake: it gives the model only 40 rows.

```python
# my_agent.py
import json


def list_orders(region: str) -> list[dict]:
    return [{"order_id": n, "region": region} for n in range(1, 101)]


TOOLS = {"list_orders": list_orders}


def answer(question, send, tools=TOOLS):
    """``send`` passes a request to your model and returns its message."""
    messages = [{"role": "user", "content": question}]
    while True:
        message = send({"model": "your-model", "messages": messages})
        messages.append(message)
        if not message.get("tool_calls"):
            return message["content"]
        for call in message["tool_calls"]:
            function = call["function"]
            rows = tools[function["name"]](**json.loads(function["arguments"]))
            content = json.dumps(rows[:40])
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
```

### 3. Write the check

It wraps the tools and records each request right before it is sent. Hollowtrace is only imported here:

```python
# check_agent.py
from my_agent import TOOLS, answer


def model(body):
    """Stands in for the model, so that the check is free and always the same."""
    if body["messages"][-1]["role"] == "tool":
        return {"role": "assistant", "content": "Done."}
    function = {"name": "list_orders", "arguments": '{"region": "EU"}'}
    call = {"id": "call_1", "type": "function", "function": function}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def run(recorder):
    tools = {name: recorder.tool(name=name)(tool) for name, tool in TOOLS.items()}

    def send(body):
        recorder.request(body)
        return model(body)

    answer("How many EU orders are there?", send, tools)
```

To ask your real model, call it in place of `model(body)`. If you use an SDK, leave `send` alone and give its
HTTP client the [hook](integration.md#record-the-request). That sees the exact bytes.

If your request has a format of its own, record the [neutral form](integration.md#other-providers).

### 4. Run it

```bash
hollowtrace contextloss check_agent.py:run
```

It exits with 1 and says that 60 of 100 records never reached the model request. Send `rows` instead of `rows[:40]`,
and it exits with 0. If it exits with 2, it could not compare something, and
[says why](integration.md#when-a-run-is-incomplete).

### 5. Keep it

Run the same command in CI on every pull request. Or use pytest, where installing Hollowtrace adds a fixture:

```python
# test_my_agent.py
import check_agent


def test_every_order_reaches_the_model(context_recorder):
    check_agent.run(context_recorder)
```

If your agent drops a field on purpose, [allow it](integration.md#allow-what-you-drop-on-purpose) with a reason.

## An agent in another language

Save the result of one tool call before anything changes it, and the body of the next model request. This is
TypeScript, and any language can do it:

```ts
import { writeFileSync } from "node:fs"

const orders = await listOrders(args)
writeFileSync("result.json", JSON.stringify(orders))

// later, right before the request goes out
writeFileSync("request.json", JSON.stringify(body))
```

Then compare them on a machine with Python 3.11 or newer:

```bash
hollowtrace contextloss --result result.json --request request.json
```

If the request has the outputs of several calls, choose one with `--call-id`. The formats of OpenAI, Anthropic,
Gemini, Bedrock and Ollama are read as they are. Both files hold real data, so keep them out of version control.

## An agent that is already deployed

Do not leave a recorder running in production. It keeps complete prompts and tool results in memory. Instead:

1. **Check the same version in CI or on a test system**, with test data and the question that went wrong.
2. **To look at one real conversation**, record only that one, in a place where you may store its data:

   ```python
   recorder = ContextRecorder()
   run_my_agent(recorder)
   recorder.save("run.trace.jsonl", include_raw_values=True)
   ```

   Copy the file to your machine, run `hollowtrace contextloss run.trace.jsonl`, and delete it. The report has no
   values, but the file does.

Several conversations at once need a [trace ID](integration.md#several-conversations-at-once) each.

## Your tools behind an MCP server

If a coding agent uses your tools through an MCP server, you need no code:

```bash
hollowtrace claude "How many orders are open?" --mcp shop
hollowtrace codex "How many orders are open?" --mcp shop
hollowtrace antigravity "How many orders are open?" --mcp shop
hollowtrace opencode "How many orders are open?" --mcp shop
```

They show what gets lost between the server and the model, and not all of them can see equally far.
[The guide](integration.md#codex-antigravity-and-opencode) explains that. Inside the server, wrap the function
that does the work, as in the steps above.
