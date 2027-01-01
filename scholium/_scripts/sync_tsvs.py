#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Sync canonical scholium/data/*.tsv tables into inline ``` tsv blocks in scholium/*.dj.

Keeps a single source of truth (export_tsvs.py -> scholium/data/*.tsv) while
ensuring `scholium check`, `scholium draw`, `scholium claims`, `pages`, `scroll`,
`slides`, `poster`, and `site` all work directly with zero external flags.
"""
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]  # scholium/

PATTERN = re.compile(
    r'(\{#(?P<id>[A-Za-z0-9_-]+)(?P<rest>[^}]*?)file="(?P<path>data/[^"]+\.tsv)"(?P<tail>[^}]*?)\}\n)'
    r'``` tsv\n.*?```',
    re.DOTALL,
)

def sync_file(dj_path: pathlib.Path) -> int:
    text = dj_path.read_text()
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        tsv_path = ROOT / m.group("path")
        tsv_body = tsv_path.read_text().strip()
        # Keep the file= attribute? No, scholium `documents::open` reads file= if present,
        # which is identical to inline body, while `scholium check` reads inline body!
        # Keeping file="..." in the attribute block lets us re-sync deterministically anytime!
        count += 1
        return f"{m.group(1)}``` tsv\n{tsv_body}\n```"

    new_text = PATTERN.sub(repl, text)
    if new_text != text:
        dj_path.write_text(new_text)
    return count

def main() -> None:
    for dj in sorted(ROOT.glob("*.dj")):
        n = sync_file(dj)
        print(f"Synced {n:2d} TSV blocks in {dj.name}")

if __name__ == "__main__":
    main()
