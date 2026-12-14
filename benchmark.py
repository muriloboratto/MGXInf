#!/usr/bin/env python3
"""Run the MGXInf CLI, bootstrapping the installed environment when available."""

import os
from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    runtime = root / ".mgxinf" / "runtime-python"
    if runtime.is_file():
        interpreter = runtime.read_text().strip()
        ready = os.environ.get("MGXINF_RUNTIME_READY")
        if ready != interpreter or os.path.abspath(sys.executable) != interpreter:
            if ready == interpreter:
                sys.exit("MGXInf: configured interpreter mismatch. Run bash install.sh to repair it.")
            os.execvp("bash", ["bash", str(root / "scripts" / "runtime.sh"), *sys.argv[1:]])
    if sys.version_info < (3, 10):
        sys.exit("MGXInf requires Python 3.10+. Run bash install.sh and use ./mgxinf.")
    sys.path.insert(0, str(root / "src"))
    from mgxinf.cli import main

    raise SystemExit(main())
