"""Regenerate RESULTS.md from results/*.json.

Usage:
    uv run python scripts/make_results.py          # write RESULTS.md
    uv run python scripts/make_results.py --check  # exit 1 if RESULTS.md is stale
"""

from __future__ import annotations

import argparse
import sys

from secondserve.results import RESULTS_MD, load_results, render_markdown


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="fail if RESULTS.md differs from the generated text"
    )
    args = parser.parse_args()

    text = render_markdown(load_results())
    if args.check:
        current = RESULTS_MD.read_text() if RESULTS_MD.exists() else ""
        if current != text:
            print("RESULTS.md is stale: run `make results`.", file=sys.stderr)
            return 1
        print("RESULTS.md is up to date.")
        return 0
    RESULTS_MD.write_text(text)
    print(f"Wrote {RESULTS_MD.name}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
