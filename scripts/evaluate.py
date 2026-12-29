"""Score ABCD test calls and write a report. Run with --help for options."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from callqa.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
