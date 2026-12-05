"""Split command line: assign whole documents to train / validation / test and save an immutable manifest.

Usage, from backend/:

    .venv/bin/python -m engireq.split list
    .venv/bin/python -m engireq.split check  --documents ID [ID ...] --licence-notes notes.json [--seed N]
    .venv/bin/python -m engireq.split create --documents ID [ID ...] --licence-notes notes.json [--seed N]

notes.json maps each document id (or filename) to the licence note you checked, for example
{"doc_09cc0b663c": "Public domain, US government work (17 U.S.C. 105)"}. A document without a note is refused.
``check`` shows duplicates and the proposed assignment and writes nothing. ``create`` writes a new manifest to
data/splits/ (never overwriting one) and sets the documents' partitions. Nothing is downloaded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

from . import config, splitting, store


def _print(manifest: dict[str, Any]) -> None:
    print(
        f"Manifest v{manifest['version']} · hash {manifest['manifest_hash']} · seed {manifest['seed']}"
        + (f" · extends {manifest['previous_manifest'][:12]}" if manifest["previous_manifest"] else "")
    )
    for split in splitting.SPLITS:
        names = [d["filename"] for d in manifest["documents"] if d["split"] == split]
        print(f"  {split:<11}{len(names):>3} documents  {', '.join(names)}")
    if manifest["duplicate_pairs"]:
        print("Duplicates kept in the same partition:")
        for pair in manifest["duplicate_pairs"]:
            print(f"  {pair['a']} ~ {pair['b']}: {'; '.join(pair['reasons'])} (exact Jaccard {pair['exact_jaccard']})")
    else:
        print("No duplicates found.")


def main(argv: Optional[list[str]] = None) -> int:
    """Command line entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(prog="python -m engireq.split", description="Source-safe document split.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="show documents and the current manifest")
    for name in ("check", "create"):
        command = sub.add_parser(name, help="propose a split without writing" if name == "check" else "write the manifest and apply it")
        command.add_argument("--documents", nargs="+", required=True)
        command.add_argument("--licence-notes", type=Path, required=True)
        command.add_argument("--seed", type=int, default=config.SPLIT_SEED)
    args = parser.parse_args(argv)

    if not store.DB_PATH.is_file():
        print(f"No database at {store.DB_PATH}.", file=sys.stderr)
        return 1
    if args.command == "list":
        with store.connection(readonly=True) as db:
            for r in db.execute("SELECT id, filename, synthetic, partition FROM documents ORDER BY filename"):
                print(f"  {r['id']}  {r['partition']:<11} {'synthetic ' if r['synthetic'] else ''}{r['filename']}")
        manifest = splitting.current()
        print(f"Current manifest: v{manifest['version']} {manifest['manifest_hash'][:12]}" if manifest else "No split manifest yet.")
        return 0
    notes = json.loads(args.licence_notes.read_text(encoding="utf-8"))
    try:
        manifest = (splitting.plan if args.command == "check" else splitting.create)(args.documents, notes, args.seed)
    except splitting.SplitRefused as error:
        print(f"Not split. {error}", file=sys.stderr)
        return 1
    _print(manifest)
    print("Nothing was written (check)." if args.command == "check" else f"Written to {splitting.SPLIT_DIR} and applied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
