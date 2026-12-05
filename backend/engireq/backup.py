"""Backup and restore of the whole workspace, for hosting without persistent storage.

A backup is a ZIP file with a consistent copy of the database (documents, passages, labels, annotations, records,
reviews and the full change log), the uploaded PDFs, the split manifests and ``backup.json``, which lists the
SHA-256 of every file. Trained models are not included: they can be retrained from the restored labels.

Restore loads a backup only into an empty workspace, so nothing existing is ever overwritten or merged. Every
entry name, size and checksum, and the database's integrity, is checked before anything is written.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import tempfile
import zipfile
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

from . import __version__, config, splitting, store

FORMAT = 1
_ALLOWED = re.compile(r"^(?:engireq\.sqlite3|backup\.json|pdfs/doc_[0-9a-f]{10}\.pdf|splits/split-v\d{3}-[0-9a-f]{12}\.json)$")


class RestoreRefused(ValueError):
    """The backup cannot be restored; the message says why."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create() -> Path:
    """Write a backup ZIP to a temporary file and return its path. The caller deletes it after sending."""
    folder = Path(tempfile.mkdtemp(prefix="engireq-backup-"))
    database = folder / "engireq.sqlite3"
    source = sqlite3.connect(store.DB_PATH)
    target = sqlite3.connect(database)
    try:
        source.backup(target)  # a consistent copy even while the app is in use
    finally:
        target.close()
        source.close()
    files: dict[str, Path] = {"engireq.sqlite3": database}
    for pdf in sorted(store.PDF_DIR.glob("doc_*.pdf")):
        files[f"pdfs/{pdf.name}"] = pdf
    for manifest in sorted(splitting.SPLIT_DIR.glob("split-*.json")) if splitting.SPLIT_DIR.is_dir() else []:
        files[f"splits/{manifest.name}"] = manifest
    with store.connection(readonly=True) as db:
        counts = {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in ("documents", "records", "audit")}
    info = {
        "format": FORMAT,
        "tool_version": __version__,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "counts": counts,
        "files": {name: _sha256(path) for name, path in files.items()},
    }
    archive = folder / "engireq-backup.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for name, path in files.items():
            zipped.write(path, name)
        zipped.writestr("backup.json", json.dumps(info, indent=1, sort_keys=True))
    database.unlink()
    return archive


def _workspace_is_empty() -> bool:
    with store.connection(readonly=True) as db:
        return db.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0


def restore(archive: Path) -> dict[str, Any]:
    """Restore a backup into an empty workspace. Returns the backup's information. Raises RestoreRefused."""
    if not _workspace_is_empty():
        raise RestoreRefused(
            "Restore only works into an empty workspace, so nothing is overwritten. Delete the current "
            "documents first (download a backup of them before you do)."
        )
    limit = config.MAX_RESTORE_MB * 1024 * 1024
    try:
        zipped = zipfile.ZipFile(archive)
    except zipfile.BadZipFile as error:
        raise RestoreRefused("This is not an EngiReq backup file.") from error
    with zipped, tempfile.TemporaryDirectory(prefix="engireq-restore-") as folder:
        names = zipped.namelist()
        unexpected = [n for n in names if not _ALLOWED.match(n)]
        if unexpected or "backup.json" not in names or "engireq.sqlite3" not in names:
            raise RestoreRefused("This is not an EngiReq backup file, or it contains unexpected entries.")
        if sum(i.file_size for i in zipped.infolist()) > limit:
            raise RestoreRefused(f"The unpacked backup is larger than the {config.MAX_RESTORE_MB} MB limit.")
        info = json.loads(zipped.read("backup.json"))
        if info.get("format") != FORMAT:
            raise RestoreRefused("This backup was made by an incompatible version.")
        root = Path(folder)
        for name in names:
            if name == "backup.json":
                continue
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(name) as source, target.open("wb") as out:
                shutil.copyfileobj(source, out)
            if info["files"].get(name) != _sha256(target):
                raise RestoreRefused(f"{name} does not match its checksum; the backup is damaged.")
        check = sqlite3.connect(root / "engireq.sqlite3")
        try:
            if check.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise RestoreRefused("The database in this backup is damaged.")
        finally:
            check.close()

        # Everything checked: now write. The database is replaced atomically; files are copied next to it.
        store.PDF_DIR.mkdir(parents=True, exist_ok=True)
        for pdf in (root / "pdfs").glob("*.pdf") if (root / "pdfs").is_dir() else []:
            shutil.copyfile(pdf, store.PDF_DIR / pdf.name)
        if (root / "splits").is_dir():
            splitting.SPLIT_DIR.mkdir(parents=True, exist_ok=True)
            for manifest in (root / "splits").glob("*.json"):
                target = splitting.SPLIT_DIR / manifest.name
                if not target.exists():
                    shutil.copyfile(manifest, target)
                    os.chmod(target, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        temporary = store.DB_PATH.with_suffix(".restoring")
        shutil.copyfile(root / "engireq.sqlite3", temporary)
        os.replace(temporary, store.DB_PATH)
    store.init()  # brings an older backup's schema up to date
    return info
