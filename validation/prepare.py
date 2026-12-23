"""Download the pinned public sources and build the isolated environments.

Run ``python validation/prepare.py`` once, with Python 3.11 or newer. It needs network access
and about 1 GB of disk space, and it writes only to ``.validation/`` in this repository.
Everything is pinned: files by SHA-256, packages by exact version. Running it again checks
what is there and repairs only what is missing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import venv
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / ".validation"
SOURCES = WORK / "sources"
ENVIRONMENTS = WORK / "envs"
CHICAGO_FIXTURE = HERE / "fixtures" / "chicago_311.json"


def manifest() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((HERE / "sources.json").read_text(encoding="utf-8"))
    return loaded


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def python_of(name: str) -> Path:
    windows = os.name == "nt"
    folder, executable = ("Scripts", "python.exe") if windows else ("bin", "python")
    return ENVIRONMENTS / name / folder / executable


def fetch(url: str, headers: dict[str, str] | None = None) -> bytes:
    if not url.startswith("https://"):
        raise ValueError("sources must use https")
    request = urllib.request.Request(
        url, headers={"User-Agent": "python-urllib", **(headers or {})}
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        return bytes(response.read())


# Sources ---------------------------------------------------------------------------------------


def wanted_files(name: str) -> dict[str, dict[str, Any]]:
    """Every file of one source: where to get it and what it must hash to."""
    source = manifest()["sources"][name]
    files = {path: {"sha256": digest} for path, digest in source.get("files", {}).items()}
    for path, part in source.get("ranges", {}).items():
        files[path] = {
            "sha256": part["sha256"],
            "headers": {"Range": f"bytes={part['first']}-{part['last']}"},
        }
    return files


def missing_files(name: str) -> list[str]:
    """Files of a source that are absent or do not match their checksum."""
    root = SOURCES / name
    return [
        path
        for path, wanted in wanted_files(name).items()
        if not (root / path).is_file() or sha256((root / path).read_bytes()) != wanted["sha256"]
    ]


def download(name: str) -> None:
    source = manifest()["sources"][name]
    wanted = wanted_files(name)
    missing = missing_files(name)
    print(f"{name}: {len(wanted) - len(missing)} of {len(wanted)} files ready", flush=True)
    for path in missing:
        url = source["download"].format(revision=source["revision"], path=urllib.parse.quote(path))
        data = fetch(url, wanted[path].get("headers"))
        if sha256(data) != wanted[path]["sha256"]:
            raise SystemExit(f"{name}/{path} does not match its checksum; nothing was written")
        target = SOURCES / name / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        print(f"  {path} ({len(data):,} bytes)", flush=True)


# Environments ----------------------------------------------------------------------------------


def locked(name: str) -> tuple[Path, list[str], str]:
    """The lock file of an environment, its extra packages and a stamp that covers both."""
    environment = manifest()["environments"][name]
    lock = HERE / "requirements" / environment["requirements"]
    extra = environment.get("packages", [])
    return lock, extra, sha256(lock.read_bytes() + "\n".join(extra).encode())


def environment_ready(name: str) -> bool:
    stamp = ENVIRONMENTS / name / "ready"
    return (
        python_of(name).is_file()
        and stamp.is_file()
        and stamp.read_text(encoding="utf-8") == locked(name)[2]
    )


def build_environment(name: str) -> None:
    if environment_ready(name):
        print(f"{name}: environment ready", flush=True)
        return
    print(f"{name}: building the environment", flush=True)
    root = ENVIRONMENTS / name
    if root.exists():
        shutil.rmtree(root)
    venv.create(root, with_pip=True)
    lock, extra, stamp = locked(name)
    pip = [str(python_of(name)), "-m", "pip", "--disable-pip-version-check", "--no-input"]
    # Without dependency resolution nothing can be installed that the lock does not name.
    subprocess.run([*pip, "install", "-q", "--no-deps", "-r", str(lock), *extra], check=True)
    subprocess.run([*pip, "check"], check=True)
    (root / "ready").write_text(stamp, encoding="utf-8")


# Chicago ---------------------------------------------------------------------------------------


def select_chicago() -> None:
    """Select the 100 rows again. The portal is live, so the result can differ over time."""
    source = manifest()["sources"]["chicago-311"]

    def query(soql: str) -> list[dict[str, str]]:
        url = f"{source['download']}?{urllib.parse.urlencode({'$query': soql})}"
        rows: list[dict[str, str]] = json.loads(fetch(url))
        return rows

    rows = query(source["query"])
    totals = query(f"{source['query']} |> SELECT status, count(*) AS n GROUP BY status")
    frozen: dict[str, Any] = {
        "retrieved": datetime.now(UTC).date().isoformat(),
        "disclaimer": source["disclaimer"],
        "totals_by_status": {row["status"]: int(row["n"]) for row in totals},
        "rows": [[row["sr_type"], row["status"]] for row in rows],
    }
    if len(rows) != 100 or sum(frozen["totals_by_status"].values()) != 100:
        raise SystemExit("the portal did not return exactly 100 rows")
    lines = ",\n".join(f"    {json.dumps(row)}" for row in frozen.pop("rows"))
    head = json.dumps(frozen, indent=2).removesuffix("\n}")
    text = f'{head},\n  "rows": [\n{lines}\n  ]\n}}\n'
    CHICAGO_FIXTURE.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {CHICAGO_FIXTURE.relative_to(HERE.parent)}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--select-chicago",
        action="store_true",
        help="only select the Chicago rows again and rewrite the frozen file",
    )
    options = parser.parse_args()
    try:
        if options.select_chicago:
            select_chicago()
            return 0
        for name, source in manifest()["sources"].items():
            if "files" in source:
                download(name)
        for name in manifest()["environments"]:
            build_environment(name)
    except (urllib.error.URLError, subprocess.CalledProcessError, OSError) as error:
        print(f"preparation stopped: {error}", file=sys.stderr)
        return 2
    print("\nReady. Next: python scripts/check.py --full")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
