# Reports

All checks return the same report. In a terminal it is a short text. With `--json` it is a versioned
JSON document on stdout, while everything else goes to stderr. In Python it is a `Report`.

- [Exit codes](#exit-codes)
- [JSON format](#json-format)
- [MCP tool discovery](#mcp-tool-discovery)
- [ContextLoss findings](#contextloss-findings)
- [GhostMemory findings](#ghostmemory-findings)
- [Errors](#errors)
- [Notes](#notes)

## Exit codes

| Code | `status` | Meaning |
| --- | --- | --- |
| 0 | `clean` | The check finished and found nothing |
| 1 | `violation` | The check finished and confirmed at least one violation |
| 2 | `incomplete` | The input was invalid, or something was unavailable, ambiguous or did not work |

If a run has both a violation and an error, the report keeps both and the exit code is 2.

`hollowtrace demo` is different. It exits with 0 when it saw every failure and every fix that it
expects, and with 2 otherwise.

## JSON format

```json
{
  "schema_version": 1,
  "hollowtrace_version": "0.5.0",
  "check": "contextloss",
  "target": "check_orders.py:run",
  "status": "violation",
  "exit_code": 1,
  "findings": [
    {
      "code": "missing-record",
      "message": "2 of 100 records never reached the model request",
      "fix": "Look between the tool result and the request for a limit, slice or token budget. Send every record, or compute the answer from the full result and send that instead.",
      "count": 2,
      "where": {
        "trace_id": "default",
        "call_id": "call_1",
        "tool": "list_orders",
        "path": "$[*]",
        "requests": [1],
        "transition": {
          "last_intact": "tool result",
          "first_changed": "request 1",
          "stages_observed": 0
        }
      },
      "instances": [{ "path": "$[98]" }, { "path": "$[99]" }]
    }
  ],
  "errors": [],
  "suppressed": [],
  "notes": [],
  "details": {
    "calls": [
      {
        "trace_id": "default",
        "call_id": "call_1",
        "tool": "list_orders",
        "status": "changed",
        "requests": [1]
      }
    ],
    "comparisons": 1,
    "arguments_compared": 0,
    "facts_checked": 0
  }
}
```

| Field | Content |
| --- | --- |
| `findings` | Confirmed violations. Equal losses are one finding with a `count` and all `instances` |
| `errors` | Reasons why the check could not finish, with `code`, `message`, `fix` and `where` |
| `suppressed` | Differences that a rule of yours allows, with the `rule`, its `reason` and the whole `finding` |
| `notes` | Facts that do not change the result |
| `where.transition` | The last step where the data was intact, and the first where it was not |
| `where.requests` | Every request of the conversation that shows the loss, counted from 1. Empty for a lost argument |
| `details.arguments_compared` | Calls of wrapped tools whose arguments were compared |
| `details.facts_checked` | Facts of your policy whose message was dropped, so that the check says something |
| `where.facts` | The names of the facts that got lost at the same place |
| `instances[].path` | Exact position in the tool result, counted from 0 |
| `instances[].key` | The record's key. Only with `--show-keys` |

For GhostMemory, `where` holds the `scenario`, the first offending `event` and its `step`, the
`store`, the `retrieval_path` and the labels under which the memory was `found_in`.
`details.scenarios` has an entry per scenario with its `outcome`, the full `timeline`, and `retained`,
`persisted` and `revived`. Each of these three is `true`, `false`, or `null` if the run did not get
far enough to know. In `separate-users` they are always `null`. There, `target` in the timeline says whether both users
found their own memory, and `leaked` whether anybody found the memory of someone else.

`schema_version` changes when a field is removed or gets a different meaning. New fields and new
codes can appear without that. The same input gives the same report, apart from the version.

## MCP tool discovery

For `hollowtrace mcp`, `check` is `mcp` and `details.tools` lists the distinct tool names
after discovery. The report omits command arguments, descriptions and schema contents.

| Code | Meaning |
| --- | --- |
| `missing-tool` | A name given with `--require-tool` was absent from the complete list |
| `duplicate-tool` | Multiple entries share a tool name |
| `empty-tool-name` | A tool name is blank |
| `invalid-tool-schema` | The input schema was missing or a schema had the wrong shape |

Input and optional output schemas must have type `object`. If present, `properties` must be
an object and `required` must list unique strings. Nested schemas are not validated.

A failed handshake, unreadable list or timeout makes the check incomplete. An empty list is
incomplete unless you named required tools, in which case their absence is a violation.

## ContextLoss findings

| Code | Meaning |
| --- | --- |
| `missing-record` | List entries did not arrive. Each one counts once, however many fields it has |
| `missing-field` | A field is absent. `null`, `""`, `0` and `false` are values, not absence |
| `missing-result` | A request has the tool call, or needs it for the first time, but not its result |
| `changed-value` | Same type, different value |
| `changed-type` | For example the number `5` became the text `"5"` |
| `unexpected-record` | The request has entries that the tool never returned |
| `unexpected-field` | The request has a field that the tool never returned |
| `broken-json` | The text stops being valid JSON, usually because it was cut. What is missing after the cut is reported as well |
| `cut-off-text` | A plain text result is shorter than it was |
| `replaced-by-text` | Structured data became prose. Hollowtrace does not judge whether it says the same |
| `wrong-result` | The request sends the result of another call under this call ID |
| `missing-fact` | A fact that you named is gone after the history was summarized or cut |

These two are about the arguments that the model gave to a tool (ActionLoss):

| Code | Meaning |
| --- | --- |
| `missing-argument` | An argument, a field in it or an item of a list did not reach the tool |
| `changed-argument` | It reached the tool with another value |

## GhostMemory findings

| Code | Meaning |
| --- | --- |
| `memory-persisted` | The memory was still found after its deletion. It never disappeared |
| `memory-revived` | The memory was verifiably gone, and a later event brought it back |
| `other-user-memory-lost` | One user's deletion also removed a memory of another user |
| `other-user-memory-found` | One user found a memory of another user |

## Errors

Any of these makes the run `incomplete`.

| Code | Meaning |
| --- | --- |
| `no-tools` | The MCP server listed no tools and the command specified no required tools |
| `invalid-input`, `invalid-policy`, `invalid-target`, `invalid-trace` | The command, the policy, the function or the trace file cannot be used. For commands that start a coding agent, `invalid-target` also means that the agent or the MCP server did not start, failed or took too long, or that the agent did not write down what the check needs |
| `target-error` | Your function raised an error. `--debug` prints the traceback |
| `nothing-compared` | No tool result was compared with a request |
| `not-delivered` | No request was captured after a tool result |
| `call-failed` | A tool returned a value, but the call ended in an error before any delivery |
| `capture-unavailable` | A value or request could not be captured completely |
| `uncaptured-result` | A request has a tool output whose raw result was never recorded |
| `unrecognized-request` | The request body has an unknown format, or mentions a recorded call in a form that cannot be read |
| `unlabelled-output` | A tool output has no call ID, and its tool name and content fit no single result |
| `unmatched-run` | A run of a tool wrapped with `recorder.tool` fits no call in the requests, or several |
| `unclear-argument` | An argument is missing under its name, but its value arrived under another, or something could not be recorded |
| `fact-not-observed` | No request has a fact that you named |
| `shortening-not-observed` | The message with a fact never left the history, so nothing was tested |
| `unreadable-history` | The provider shortened the history on its side, and a fact may be gone |
| `ambiguous-call` | A call ID appears more than once where it must be unique |
| `ambiguous-records` | Records differ and cannot be paired without guessing |
| `probe-ineffective` | The planted memory was not found before its deletion, or not by its own user |
| `retained-control-missing` | An unrelated memory disappeared |
| `never-planted-found` | Search returned a marker that was never stored |
| `summary-not-observed` | Search did not change after summarizing |
| `backup-empty` | The store wrote nothing that could be backed up |
| `restore-not-observed` | A memory written after the backup survived the restore |
| `update-not-observed` | An unrelated update from the same queue never arrived |
| `write-not-observed` | A new memory was not found |
| `users-not-separate` | One user found the memory of another, so their deletions cannot be told apart |
| `capability-missing` | The scenario needs a method that the store does not have |
| `adapter-error` | The store raised an error |
| `workspace-error` | The run's own directory could not be created, restored or removed |

## Notes

| Code | Meaning |
| --- | --- |
| `reordered` | Records arrived in a different order |
| `script-chose` | Only for `hollowtrace codex`. A script that the model wrote received the whole result and gave the model something else, or the model asked for less output |
| `request-not-visible` | Only for `hollowtrace antigravity`. The report calls something a request that Antigravity received one step before |
| `direct-tool-calls` | Only for `hollowtrace opencode`. The model called the tools directly and not in a script |
| `duplicate-keys` | Several records share a key and were paired by value |
| `paired-by-position` | Records have no usable key, so changed ones were paired by position |
| `wrapped-json` | The JSON is embedded in other text |
| `python-repr` | The result was sent as a Python `repr` |
| `other-media` | Images or files in the tool output were not compared |
| `history-trimmed` | A later request dropped a call together with its result |
| `side-request` | A request before the delivery mentions neither the call nor its result, and a later one does. With facts: it does not continue the conversation |
| `uncaptured-result` | A tool output was skipped because of `--ignore-uncaptured` |
| `unused-rule` | A rule in your policy matched nothing |
