"""Print the interpreter and which AdaptiveRAG dependencies import.

This does not download models. A missing heavy dependency is reported as
not installed; that is expected until a later phase installs requirements.txt.
"""

from __future__ import annotations

import importlib
import sys


OPTIONAL_MODULES = (
    "yaml",
    "numpy",
    "pandas",
    "sklearn",
    "matplotlib",
    "pypdf",
    "torch",
    "transformers",
    "sentence_transformers",
    "faiss",
    "streamlit",
    "pytest",
)


def main() -> int:
    print(f"python={sys.version.split()[0]}")
    print(f"executable={sys.executable}")
    failed = 0
    for name in OPTIONAL_MODULES:
        try:
            importlib.import_module(name)
        except ImportError:
            print(f"missing {name}")
            failed += 1
        else:
            print(f"ok {name}")
    print(f"missing_count={failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
