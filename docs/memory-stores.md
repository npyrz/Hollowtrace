# Connect GhostMemory to your store

GhostMemory plants a memory in a disposable copy of your store, deletes it, and looks for it again
after events that tend to bring deleted data back. You write a small adapter. It tests the code
around your store as much as the store itself, so let it call the same functions your agent calls.

- [The adapter](#the-adapter)
- [The scenarios](#the-scenarios)
- [Where to put things](#where-to-put-things)
- [Stores that keep data elsewhere](#stores-that-keep-data-elsewhere)
- [Chroma, Mem0, pgvector and other vector stores](#chroma-mem0-pgvector-and-other-vector-stores)
- [Keep it safe](#keep-it-safe)
- [When a run is inconclusive](#when-a-run-is-inconclusive)
- [Contribute an adapter](#contribute-an-adapter)

## The adapter

Hollowtrace calls your function with a `Workspace` and expects a store back. It calls it again for
every new session, so the store must open what an earlier session wrote.

| Method | Required | What it does |
| --- | --- | --- |
| `add(memory_id, text)` | yes | Store a memory. Return the ID to delete it by if your store picks its own |
| `delete(memory_id)` | yes | Delete it the way your application does |
| `search(query)` | yes | Return what your agent would see, as strings, dictionaries or `Hit(text, source)` |
| `close()` | yes | Release every file and connection |
| `summarize(memory_ids)` | for `derived-summary` | Write a summary made from these memories |
| `apply_update(update)` | for `delayed-update` | Handle a write from a queue, a replica or another device |
| `reset()` | for `reset` | Delete everything |
| `rebuild_index()` | for `outdated-index` | Bring the search index up to date |
| `for_user(user_id)` | for `shared-deletion` and `separate-users` | Return the store as this user sees it |
| `backup(target)`, `restore(source)` | no | Only for stores that keep data outside the workspace |

Any of them may be `async`, and so may the function that opens the store. All of a scenario runs in one
event loop, so a connection stays usable. Inside a running loop, for example in an `async` test, use
`await asyncio.to_thread(check_memory, open_store)`.

If `search` returns dictionaries, every text in them counts, also in nested ones such as
`{"results": [{"memory": "..."}]}`. Anything the agent receives is a place where a deleted memory can
survive.

`Hit` lets you say where a text came from, for example `Hit(text, "summary")`. The report repeats
this label, so you see which copy survived.

[`examples/sqlite_memory`](../examples/sqlite_memory) has a store and its adapter in two short
files. The README shows a store that needs no adapter because its methods already have these names.

Run it from the command line or from Python:

```console
hollowtrace ghostmemory check_memory.py:open_store
```

```python
check_memory(open_store, scenarios=["backup-restore", "delayed-update"]).require_clean()
```

## The scenarios

Each scenario runs in its own new directory, with its own store. After each event Hollowtrace
searches for three things: the deleted memory, an unrelated memory that must survive, and a marker
that was never stored.

| Scenario | What happens | Runs by default |
| --- | --- | --- |
| `derived-summary` | A summary is made from the memory. Then the memory is deleted | yes |
| `backup-restore` | A backup is taken, the memory is deleted, the backup is restored, twice | yes |
| `delayed-update` | An old update to the memory was held back in a second database. It arrives after the deletion, twice | yes |
| `reset` | Everything is deleted at once. Then the store must accept a new memory | no |
| `stale-cache` | A second session searches and stays open. The first one deletes the memory. Then the second one searches again | no |
| `outdated-index` | The memory is deleted. Then the search index is rebuilt, twice | no |
| `shared-deletion` | Two users store the same text. One deletes it, and the other must keep it | no |
| `separate-users` | Two users store different memories. Nobody may find the memory of someone else, also after a backup is restored | no |

Choose the last five by name, for example `--scenario stale-cache --scenario reset`. `--scenario` replaces
the default list, so name everything that should run.

Different failures have different names:

- `memory-persisted`: the memory was still found right after the deletion. It never disappeared.
- `memory-revived`: its absence was verified first, and a later event brought it back.
- `other-user-memory-lost`: one user's deletion also removed what another user had stored.
- `other-user-memory-found`: one user found what another user had stored.

A backup restore counts only if it really happened. Hollowtrace writes another memory after the
backup and expects it to be gone after the restore. A delayed delivery counts only if an unrelated
update from the same queue arrives.

### Stale caches

`stale-cache` needs no extra method, but it opens your store twice at the same time, like two processes of
your application. A store that locks its files cannot do that, and the run is then inconclusive. A cache
that expires after a while is reported too, because the memory is still found after its deletion. If you
accept that delay, leave this scenario out.

### Outdated indexes

`rebuild_index` should do what your application does to refresh its search: run the indexing job, or
rebuild the index from the stored records. If search finds the memory after the deletion and before the
rebuild, the deletion left it in the index. If it only comes back with the rebuild, the deletion left it
in the source of the index. If your index updates itself with every write, you do not need this scenario.

### Several users

`for_user` returns the store limited to one user. If your store already takes a user, pass it on:

```python
def for_user(self, user_id):
    return Adapter(self.client, user_id)
```

Hollowtrace uses the views of several users in turns. If your store keeps the current user in a shared
connection, set it again before every call, as your application has to.

In `shared-deletion`, both users store the same text, because that is where a store that keeps equal texts only once goes wrong.
If the returned store has a `reset`, it is tested as well. It must do what your application does when one
user deletes everything they have. `close` is only called on the store that `for_user` came from.

### Leaks between users

`separate-users` plants one memory for each of two users. Then each of them searches for both, and so does a
third user who never stored anything. The owner always searches first, so a cache that forgets whose answer
it holds is found too. The check is repeated after every step:

1. in the same session, and after the store is reopened
2. after each user's memory is summarized, if the store of `for_user` has `summarize`
3. after the search index is rebuilt, if your store has `rebuild_index`
4. after a backup, a new memory and the restore of that backup

Search has to find each memory for its own user. If it does not, the run is inconclusive, because a
search that finds nothing proves nothing.

It tests the user filter behind `for_user`, so let that take the same way as your agent. It does not test who
may log in as whom, whether one user can delete by the ID of another, or what the model says.

## Where to put things

`workspace.data` is what your backup covers. Hollowtrace copies it, using SQLite's own backup
function for SQLite files, and later replaces it with that copy. `workspace.outside_backup` is never
rolled back. Records of deletions belong there, because a restored backup would also restore the old
list of deletions.

In production, that second place can be another database, an append-only log or a table that your
restore procedure skips. What matters is that it is applied before anyone can read restored data.

## Stores that keep data elsewhere

If your store cannot live in `workspace.data`, for example because it runs in a container, implement
`backup` and `restore`. Hollowtrace passes an empty directory for the backup and later the same
directory for the restore.

## Chroma, Mem0, pgvector and other vector stores

Search in a vector store always returns the nearest entries, so make sure that the limit is large
enough to include the planted memories. Use a local, deterministic embedding function in tests. It
needs no network and gives the same result every time. For example, count the words of a text into a
fixed number of buckets.

Three examples connect real libraries this way. Copy the one that is closest to yours:

- [`chroma_memory`](../examples/chroma_memory): Chroma on disk. Hollowtrace backs up its folder.
- [`mem0_memory`](../examples/mem0_memory): Mem0 with local Qdrant and without telemetry. Mem0 picks the
  IDs, and every user has their own view.
- [`pgvector_memory`](../examples/pgvector_memory): Postgres, so it makes its own backups. A restore
  applies the deletions in the same transaction.

## Keep it safe

Hollowtrace creates its own temporary directory for each run, refuses a `--work-dir` that already
exists, and removes only what it created. It cannot know what your adapter opens. Use the paths in
`workspace`, use a throwaway collection for remote stores, and never pass production credentials to a
test that calls `delete` and `reset`.

## When a run is inconclusive

Exit code 2 means that a control failed, so neither a pass nor a violation would be honest.

| Code | Usual cause |
| --- | --- |
| `probe-ineffective` | Search did not find the memory before the deletion. The query does not match, or the limit is too small |
| `backup-empty` | The store writes its files outside `workspace.data` |
| `restore-not-observed` | The store still uses the old files, often an open connection or a cache |
| `users-not-separate` | `for_user` returns a store that also searches other users' memories. `separate-users` reports that as a violation |
| `capability-missing` | The scenario needs an optional method. Add it, or choose scenarios with `--scenario` |
| `adapter-error` | Your store raised an error. Run again with `--debug` to see the traceback |

`--keep-files --work-dir some/new/folder` leaves the files in place so that you can look at them.

## Contribute an adapter

A new example for a store that people use is a good first contribution. It takes one folder and one
list entry:

1. Copy `examples/sqlite_memory` to `examples/your_store`. Keep the store in `memory_store.py`, as an
   application would write it, without importing Hollowtrace.
2. Change the adapter in `check_memory.py`. Run it from inside the folder:

   ```console
   hollowtrace ghostmemory check_memory.py:open_store
   ```

3. Break it on purpose. Remove the line that applies the deletion records and run it again. It must
   exit with 1 and report `memory-revived` for `backup-restore`.
4. Add an `Example(...)` entry to `EXAMPLES` in [`scripts/release.py`](../scripts/release.py), with
   the line you removed in step 3. Add the command to [`examples/README.md`](../examples/README.md)
   and [`examples/ci/hollowtrace.yml`](../examples/ci/hollowtrace.yml).
5. Run `python scripts/check.py`. It makes your change in a temporary copy, and passes only if the
   check fails with exactly that finding and passes again afterwards.

If the store needs a package, add it to the `stores` extra in `pyproject.toml` and the entry to
`STORE_EXAMPLES`. `python scripts/check.py --stores` runs those. It must work offline and without an
account. A server is fine if CI can start it.
