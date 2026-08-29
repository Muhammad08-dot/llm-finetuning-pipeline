"""Ensure the repository root is importable when running pytest from it.

Modules like ``dataset``, ``finetune``, ``main`` and ``streamlit_app`` live
at the repository root and are imported by name (e.g. ``from dataset import
prepare_instruction_dataset``).  Adding this conftest makes the repository
root the basedir for test collection so those modules can be imported without
extra path manipulation.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))