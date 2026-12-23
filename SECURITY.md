# Security

## Report a problem

Please do not open a public issue for a security problem. Use **Security → Report a vulnerability**
on the GitHub page of this repository, which sends a private report to the maintainers. Include the
version, what you did and what happened. Use synthetic data in your example.

Only the latest release gets security fixes.

## What counts

- A raw value, marker, credential or record key that appears in a report, error or log without
  `--show-keys` or `--debug`
- GhostMemory changing or deleting anything outside the directory that it created for a run
- A network connection made by Hollowtrace
- A crafted trace, request or policy file that runs code or makes a check pass although data is
  missing

## What to know when you use it

- `hollowtrace contextloss file.py:run` and `hollowtrace ghostmemory file.py:open_store` import and run
  that Python file. Only use files you trust. Reading a saved trace or JSON file never runs code.
- Saved traces contain complete prompts and tool results. Treat them like the data in them.
- A GhostMemory adapter calls `delete` and `reset` on whatever it opens. Give it the workspace that it
  receives, never a real store.
