"""Hollowtrace: find what your AI agent lost, and what it should have forgotten.

Independent checks share one report format:

* ContextLoss: :class:`ContextRecorder` compares tool results with outgoing model requests.
* ActionLoss: the same recorder compares a model's arguments with those that a tool received.
* GhostMemory: :func:`check_memory` deletes a memory and looks for it after a restore, a
  delayed update or a summary.
"""

__version__ = "0.2.2"

from hollowtrace.contextloss import Allow, ContextPolicy, ContextRecorder, Fact
from hollowtrace.ghostmemory import Hit, Update, Workspace, check_memory
from hollowtrace.report import CheckFailed, Finding, Instance, Note, Problem, Report, Suppressed

__all__ = [
    "Allow",
    "CheckFailed",
    "ContextPolicy",
    "ContextRecorder",
    "Fact",
    "Finding",
    "Hit",
    "Instance",
    "Note",
    "Problem",
    "Report",
    "Suppressed",
    "Update",
    "Workspace",
    "__version__",
    "check_memory",
]
