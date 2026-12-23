"""Load the function a command names, such as ``my_store.py:open_store``."""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any


class TargetError(Exception):
    """A target that cannot be loaded. ``cause`` may hold user data, the message does not."""

    def __init__(self, message: str, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.cause = cause


def split_target(text: str) -> tuple[str, str] | None:
    """Split ``file.py:name`` or ``package.module:name``. Returns None for a plain path."""
    place, separator, name = text.rpartition(":")
    # In C:\work\run.jsonl the part after the colon is a path, not a name.
    if not separator or not name.isidentifier() or len(place) < 2:
        return None
    return place, name


def load_target(text: str) -> Callable[..., Any]:
    parts = split_target(text)
    if parts is None:
        example = Path(text).name if text.endswith(".py") else "my_checks.py"
        raise TargetError(f"name a function, for example {example}:run")
    place, name = parts
    module = _load_module(place)
    function = getattr(module, name, None)
    if function is None:
        raise TargetError(f"{Path(place).name} has nothing called {name}")
    if not callable(function):
        raise TargetError(f"{name} in {Path(place).name} is not a function or class")
    return function  # type: ignore[no-any-return]


def _load_module(place: str) -> ModuleType:
    try:
        if not place.endswith(".py"):
            if "" not in sys.path:
                sys.path.insert(0, "")
            return importlib.import_module(place)
        path = Path(place).resolve()
        if not path.is_file():
            raise TargetError(f"{Path(place).name} does not exist")
        # Imports next to the file should work, as they do for `python file.py`.
        sys.path.insert(0, str(path.parent))
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise TargetError(f"{path.name} cannot be loaded")
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)
        return module
    except (Exception, SystemExit) as error:
        if isinstance(error, TargetError):
            raise
        raise TargetError(
            f"importing {Path(place).name} raised {describe_error(error)}", error
        ) from None


def call_target(function: Callable[..., Any], *arguments: Any) -> Any:
    """Call a function that may be ``async``."""
    result = function(*arguments)
    if inspect.isawaitable(result):
        import asyncio

        async def wait() -> Any:
            return await result

        return asyncio.run(wait())
    return result


def describe_error(error: BaseException) -> str:
    """The type and place of an error. Its message could quote raw data, so it is left out."""
    frames = traceback.extract_tb(error.__traceback__)
    own = Path(__file__).parent
    outside = [
        f
        for f in frames
        if own not in Path(f.filename).parents and not f.filename.startswith("<frozen")
    ]
    name = type(error).__name__
    if isinstance(error, ModuleNotFoundError) and error.name:
        name += f" for {error.name!r}"
    return f"{name} at {Path(outside[-1].filename).name}:{outside[-1].lineno}" if outside else name
