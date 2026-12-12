"""Module execution entrypoint for `python3 -m cocoa_roast_pyrazine`."""

from __future__ import annotations

import sys
from typing import Sequence

from cocoa_roast_pyrazine.cli import main as cli_main


def run_entrypoint(argv: Sequence[str] | None = None) -> int:
    """Dispatch CLI arguments and normalize unexpected top-level errors."""
    args = list(sys.argv[1:] if argv is None else argv)
    try:
        return int(cli_main(args))
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        return 130
    except ValueError as exc:
        sys.stderr.write(f"cocoa_roast_pyrazine error: {exc}\n")
        return 2


def entrypoint() -> None:
    """Console script hook registered in pyproject.toml."""
    raise SystemExit(run_entrypoint())


if __name__ == "__main__":
    entrypoint()
