"""Source-safe splitting: whole documents to train / validation / test, duplicates kept together, saved immutably.

1. Duplicates are detected before splitting: identical files (SHA-256 of the PDF), identical text (SHA-256 of the
   normalized text) and near-duplicate text (MinHash over word 5-grams, estimated Jaccard >= the configured value).
   Duplicates form groups (union-find), and a group is always assigned to one partition.
2. Groups are shuffled with a fixed seed and assigned, largest share still missing first, so the document counts come
   close to 70/15/15. Synthetic documents never enter a split.
3. The result is written as a manifest (seed, ratios, method, every document with its hashes and licence note, the
   duplicate groups and pairs, the assignment) named by its own hash. A manifest file is never overwritten. A later
   manifest may only add documents: everything already assigned keeps its partition, and a new document that
   duplicates an assigned one joins that one's partition.

Every document in a split needs a licence note supplied by a person; this module never decides what may be used.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import stat
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Optional

import numpy as np

from . import config, store

SPLITS = ("train", "validation", "test")
SPLIT_DIR = store.DATA_DIR / "splits"
_PRIME = (1 << 31) - 1


class SplitRefused(ValueError):
    """The split may not be made: missing licence notes, unknown or synthetic documents, or a conflict."""


# --- text, hashing and MinHash ------------------------------------------------------------------


def normalized_text(blocks: list[str]) -> str:
    """Lowercase words only, so layout, spacing and punctuation differences do not hide a duplicate."""
    return " ".join(re.findall(r"\w+", " ".join(blocks).lower()))


def shingles(text: str, size: int = config.SHINGLE_WORDS) -> set[str]:
    """The word n-grams of a text, for MinHash."""
    words = text.split()
    if len(words) <= size:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def _hash31(shingle: str) -> int:
    return int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big") % _PRIME


def minhash(items: set[str], permutations: int = config.MINHASH_PERMUTATIONS, seed: int = config.SPLIT_SEED) -> np.ndarray:
    """MinHash signature with seeded universal hash functions h(x) = (a*x + b) mod p, p = 2^31 - 1."""
    generator = np.random.default_rng(seed)
    a = generator.integers(1, _PRIME, size=permutations, dtype=np.uint64)
    b = generator.integers(0, _PRIME, size=permutations, dtype=np.uint64)
    if not items:
        return np.full(permutations, _PRIME, dtype=np.uint64)
    x = np.array([_hash31(s) for s in items], dtype=np.uint64)
    return ((np.outer(x, a) + b) % _PRIME).min(axis=0)


def estimated_jaccard(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Share of equal MinHash values: an estimate of the Jaccard similarity."""
    return float(np.mean(sig_a == sig_b))


def exact_jaccard(a: set[str], b: set[str]) -> float:
    """|A ∩ B| / |A ∪ B| of two shingle sets."""
    return len(a & b) / len(a | b) if a | b else 1.0


# --- duplicate groups ---------------------------------------------------------------------------


def duplicate_groups(documents: list[dict[str, Any]], threshold: float = config.NEAR_DUPLICATE_JACCARD) -> dict[str, Any]:
    """documents: [{id, sha256, text}]. Returns {text_sha256, pairs, groups} with every reason for each link."""
    parent = {d["id"]: d["id"] for d in documents}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    text_sha = {d["id"]: hashlib.sha256(d["text"].encode()).hexdigest() for d in documents}
    sets = {d["id"]: shingles(d["text"]) for d in documents}
    signatures = {doc_id: minhash(items) for doc_id, items in sets.items()}
    pairs = []
    ordered = sorted(documents, key=lambda d: d["id"])
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            reasons = []
            if a["sha256"] == b["sha256"]:
                reasons.append("same file (SHA-256)")
            if text_sha[a["id"]] == text_sha[b["id"]]:
                reasons.append("same normalized text (SHA-256)")
            estimate = estimated_jaccard(signatures[a["id"]], signatures[b["id"]])
            if estimate >= threshold:
                reasons.append(f"near-duplicate text (MinHash Jaccard {estimate:.3f} >= {threshold})")
            if reasons:
                union(a["id"], b["id"])
                pairs.append(
                    {
                        "a": a["id"],
                        "b": b["id"],
                        "reasons": reasons,
                        "minhash_jaccard": round(estimate, 4),
                        "exact_jaccard": round(exact_jaccard(sets[a["id"]], sets[b["id"]]), 4),
                    }
                )
    groups: dict[str, list[str]] = {}
    for d in ordered:
        groups.setdefault(find(d["id"]), []).append(d["id"])
    return {"text_sha256": text_sha, "pairs": pairs, "groups": sorted(groups.values())}


# --- assignment ---------------------------------------------------------------------------------


def assign(
    groups: list[list[str]], fixed: dict[str, str], seed: int = config.SPLIT_SEED, ratios: dict[str, float] = config.SPLIT_RATIOS
) -> dict[str, str]:
    """Partition per document. ``fixed`` holds earlier assignments, which never change; a group with a fixed member
    goes where that member is. Other groups are shuffled with the seed and each goes to the split furthest below
    its target share of documents."""
    result: dict[str, str] = {}
    free_groups = []
    for group in groups:
        anchored = {fixed[d] for d in group if d in fixed}
        if len(anchored) > 1:
            raise SplitRefused(f"Documents {group} are duplicates but already sit in different partitions {sorted(anchored)}.")
        if anchored:
            partition = next(iter(anchored))
            for d in group:
                result[d] = partition
        else:
            free_groups.append(sorted(group))
    generator = random.Random(seed)
    free_groups.sort()
    generator.shuffle(free_groups)
    total = sum(len(g) for g in groups)
    counts = {s: sum(1 for p in result.values() if p == s) for s in SPLITS}
    for group in free_groups:
        deficits = {s: ratios[s] * total - counts[s] for s in SPLITS}
        target = max(SPLITS, key=lambda s: (deficits[s], -SPLITS.index(s)))
        for d in group:
            result[d] = target
        counts[target] += len(group)
    return result


# --- manifests ----------------------------------------------------------------------------------


def _manifest_hash(manifest: dict[str, Any]) -> str:
    core = {k: v for k, v in manifest.items() if k not in ("created_at", "manifest_hash")}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()


def manifests(directory: Path = SPLIT_DIR) -> list[dict[str, Any]]:
    """All manifests, oldest first, each checked against its own hash."""
    found = []
    for path in sorted(directory.glob("split-*.json")) if directory.is_dir() else []:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if _manifest_hash(manifest) != manifest.get("manifest_hash"):
            raise SplitRefused(f"{path.name} does not match its own hash; a split manifest must never be edited.")
        found.append(manifest)
    return sorted(found, key=lambda m: m["version"])


def current(directory: Path = SPLIT_DIR) -> Optional[dict[str, Any]]:
    """The newest split manifest, or None."""
    found = manifests(directory)
    return found[-1] if found else None


def locked_documents(directory: Path = SPLIT_DIR) -> dict[str, str]:
    """document id -> partition for every document in the current manifest; these partitions cannot be changed."""
    manifest = current(directory)
    return {d["id"]: d["split"] for d in manifest["documents"]} if manifest else {}


def plan(document_ids: list[str], licence_notes: dict[str, str], seed: int = config.SPLIT_SEED, directory: Path = SPLIT_DIR) -> dict[str, Any]:
    """The manifest that ``create`` would write, without writing anything. Reads the database read-only."""
    previous = current(directory)
    fixed = {d["id"]: d["split"] for d in previous["documents"]} if previous else {}
    wanted = sorted(set(document_ids) | set(fixed))
    with store.connection(readonly=True) as db:
        rows = (
            {
                r["id"]: dict(r)
                for r in db.execute(f"SELECT id, filename, sha256, synthetic FROM documents WHERE id IN ({','.join('?' * len(wanted))})", wanted)
            }
            if wanted
            else {}
        )
        texts: dict[str, list[str]] = {}
        for r in (
            db.execute(
                f"SELECT document_id, text FROM blocks WHERE document_id IN ({','.join('?' * len(wanted))}) " "ORDER BY document_id, block_id", wanted
            )
            if wanted
            else []
        ):
            texts.setdefault(r["document_id"], []).append(r["text"])
    missing = sorted(set(wanted) - set(rows))
    if missing:
        raise SplitRefused(f"Unknown documents: {missing}")
    synthetic = sorted(d for d in wanted if rows[d]["synthetic"])
    if synthetic and not config.DEMO:
        raise SplitRefused(f"Synthetic documents never enter a split: {synthetic}")
    previous_notes = {d["id"]: d["licence_note"] for d in previous["documents"]} if previous else {}
    notes = {d: (licence_notes.get(d) or licence_notes.get(rows[d]["filename"]) or previous_notes.get(d) or "").strip() for d in wanted}
    without = sorted(rows[d]["filename"] for d in wanted if not notes[d])
    if without:
        raise SplitRefused(f"Every document needs a licence note from you before it is split. Missing for: {without}")
    if not wanted:
        raise SplitRefused("No documents were given.")

    documents = [{"id": d, "sha256": rows[d]["sha256"], "text": normalized_text(texts.get(d, []))} for d in wanted]
    duplicates = duplicate_groups(documents)
    assignment = assign(duplicates["groups"], fixed, seed)
    group_of = {d: i for i, g in enumerate(duplicates["groups"]) for d in g}
    manifest: dict[str, Any] = {
        "version": (previous["version"] + 1) if previous else 1,
        "previous_manifest": previous["manifest_hash"] if previous else None,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "demo": config.DEMO,
        "ratios": config.SPLIT_RATIOS,
        "unit": "whole source documents",
        "duplicate_detection": {
            "file": "SHA-256 of the PDF bytes",
            "text": "SHA-256 of the normalized text (lowercase words)",
            "near_duplicate": f"MinHash, {config.MINHASH_PERMUTATIONS} permutations, word {config.SHINGLE_WORDS}-grams, "
            f"estimated Jaccard >= {config.NEAR_DUPLICATE_JACCARD}",
        },
        "documents": [
            {
                "id": d,
                "filename": rows[d]["filename"],
                "sha256": rows[d]["sha256"],
                "text_sha256": duplicates["text_sha256"][d],
                "licence_note": notes[d],
                "split": assignment[d],
                "duplicate_group": group_of[d],
                "kept_from_previous": d in fixed,
            }
            for d in wanted
        ],
        "duplicate_groups": duplicates["groups"],
        "duplicate_pairs": duplicates["pairs"],
        "counts": {s: sum(1 for d in wanted if assignment[d] == s) for s in SPLITS},
    }
    manifest["manifest_hash"] = _manifest_hash(manifest)
    return manifest


def create(document_ids: list[str], licence_notes: dict[str, str], seed: int = config.SPLIT_SEED, directory: Path = SPLIT_DIR) -> dict[str, Any]:
    """Write a new manifest (never overwriting one) and set every listed document's partition from it."""
    manifest = plan(document_ids, licence_notes, seed, directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"split-v{manifest['version']:03d}-{manifest['manifest_hash'][:12]}.json"
    with open(path, "x", encoding="utf-8") as handle:  # "x" fails if the file exists: manifests are never overwritten
        json.dump(manifest, handle, indent=1, sort_keys=True)
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # read-only on disk
    with store.connection() as db:
        db.executemany("UPDATE documents SET partition = ? WHERE id = ?", [(d["split"], d["id"]) for d in manifest["documents"]])
    return manifest
