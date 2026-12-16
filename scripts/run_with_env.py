"""Load KEY = value lines from an env file into this process, then run `typedmoral.run`.

    python run_with_env.py <env file> <typedmoral.run arguments...>

The values stay in this process's environment; nothing is printed or written.
"""
import os
import sys
from pathlib import Path

for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    s = line.strip()
    if s and not s.startswith("#") and "=" in s:
        k, _, v = s.partition("=")
        os.environ[k.replace("export ", "").strip()] = v.strip().strip('"').strip("'")

from typedmoral.run import main  # noqa: E402

sys.exit(main(sys.argv[2:]))
