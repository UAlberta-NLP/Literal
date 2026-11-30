#!/usr/bin/env python
# -*- coding:utf-8 -*-
"""Run entailmenttest.py for every English version against its source Greek text.

Versions run sequentially (one model, one GPU). Completed versions are skipped
via entailmenttest.py's own resume logic, so this script can be re-run safely.
"""

import argparse
import subprocess
import sys

# Greek source per English version, following the paper's source-history mapping.
REF_COLS_PER_VERSION = {
    "ASV": "GRE_CRIT",
    "RSV": "GRE_CRIT",
    "ESV": "GRE_CRIT",
    "HCSB": "GRE_CRIT",
    "NASB": "GRE_CRIT",
    "MESSAGE": "GRE_CRIT",
    "BBE": "GRE_CRIT",
    "WEB": "GRE_MAJO",
    "KJV": "GRE_RECE",
    "NKJV": "GRE_RECE",
    "CEV": "GRE_CRIT",
    "GNT": "GRE_CRIT",
    "NCV": "GRE_CRIT",
    "NIV": "GRE_CRIT",
    "NLT": "GRE_CRIT",
    "NET": "GRE_CRIT",
    "GW": "GRE_CRIT",
}


def main():
    parser = argparse.ArgumentParser(description="Run all versions for one task.")
    parser.add_argument(
        "-t", "--task", default="entail", choices=["entail", "literal"],
        help="Task passed through to entailmenttest.py",
    )
    args = parser.parse_args()

    failed = []
    for english, greek in REF_COLS_PER_VERSION.items():
        print(f"\n=== {english} vs {greek} ({args.task}) ===", flush=True)
        ret = subprocess.run(
            [sys.executable, "entailmenttest.py", "-e", english, "-g", greek,
             "--task", args.task]
        )
        if ret.returncode != 0:
            failed.append(english)
            print(f"!!! {english} failed (exit {ret.returncode}); continuing", flush=True)

    if failed:
        print(f"\nFailed versions: {failed}")
        sys.exit(1)
    print("\nAll versions complete.")


if __name__ == "__main__":
    main()
