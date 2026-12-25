"""Imported first by every script: puts the project root on sys.path and redirects temp dirs to D:."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.common  # noqa: E402,F401  (sets TEMP/TMP/MPLCONFIGDIR to the project .cache)
