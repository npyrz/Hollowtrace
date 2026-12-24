# What a report reveals

Hollowtrace runs on your machine and sends nothing anywhere. It has no telemetry, no update check and
no account. No module in the package imports networking code, and a test makes sure of that.

It does see sensitive data, because it reads complete tool results and prompts. This page says where
that data can show up.

## Never in reports, errors or logs

- Values from tool results, requests, memories or markers
- Messages of exceptions that your code raised, because they often quote data
- Record keys such as order numbers, unless you pass `--show-keys`
- Object keys that look like data, such as an email address or an ID. They print as `<hidden>`

## Always visible

- Names of tools, stages, stores and fields, and the labels in `Hit(text, source)`
- Object keys that read like a field name. If your data uses people's names as object keys, `Anna`
  looks like any other field and is printed
- Trace IDs and tool-call IDs, exactly as you or the SDK chose them. Do not put a customer's name in
  a trace ID
- Counts, positions, lengths and types
- The target as you typed it, including the path
- The policy: paths, selectors such as `orders[order_id=12]`, and reasons
- For an exception, its type, file name and line number

If a field name is sensitive in itself, do not publish the report.

## Only when you ask

| Option | What it adds |
| --- | --- |
| `--show-keys` | The keys of affected records, and object keys that are otherwise hidden |
| `--github-summary`, `--hollowtrace-github-summary` | Nothing new, but the page of a public repository's run is public. It holds [less than the log](integration.md#show-results-on-github) |
| `--debug` | Full tracebacks on stderr. They can contain raw data |
| `recorder.save(..., include_raw_values=True)` | A trace file with complete prompts, tool results and the arguments of wrapped tools. Keep it out of version control and CI artifacts |
| `--keep-files` | The test store of a GhostMemory run. It only holds synthetic memories, unless your adapter adds something |

Output that your own code prints goes to stderr unchanged, so that `--json` stays valid. Hollowtrace
does not filter it.

## Telemetry in other libraries

A check runs your real code with your real libraries. Some of them send usage data by default. Mem0
does, and [`validation/cases/mem0_store.py`](../validation/cases/mem0_store.py) shows how to turn it
off.
