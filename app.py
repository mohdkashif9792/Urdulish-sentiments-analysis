from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    streamlit_script = Path(__file__).resolve().with_name("sentiment_ui.py")
    command = [sys.executable, "-m", "streamlit", "run", str(streamlit_script), *sys.argv[1:]]
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
