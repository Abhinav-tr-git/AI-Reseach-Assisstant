"""
Root conftest.py — shared pytest configuration for the entire test suite.

Centralises the sys.path manipulation so individual test files don't each
need their own fragile sys.path.insert() call. pytest discovers this file
automatically before collecting any tests.
"""
from __future__ import annotations

import os
import sys

# Make the project root importable so `from src.xxx import yyy` works in all tests.
# This is equivalent to running pytest from the ai_research_assistant/ directory.
_project_root = os.path.dirname(__file__)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
