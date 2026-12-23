"""Hollowtrace: find what your AI agent lost, and what it should have forgotten."""

__version__ = "0.1.0"

from hollowtrace.contextloss import Allow, ContextPolicy, ContextRecorder
from hollowtrace.report import CheckFailed, Finding, Instance, Note, Problem, Report, Suppressed

__all__ = [
    "Allow",
    "CheckFailed",
    "ContextPolicy",
    "ContextRecorder",
    "Finding",
    "Instance",
    "Note",
    "Problem",
    "Report",
    "Suppressed",
    "__version__",
]
