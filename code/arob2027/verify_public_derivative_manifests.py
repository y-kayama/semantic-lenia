#!/usr/bin/env python3
"""
verify_public_derivative_manifests.py
=====================================
Self-contained CPU verifier for the sanitized public derivatives in:
  1. code/arob2027/external_independent_replication_kit_20260913_v1/
  2. data/arob2027/fixed_context_loop_aa4/

Verifies:
  - Both PUBLIC_RELEASE_SHA256_MANIFEST.csv manifests and .sha256 sidecars
    match every real payload file (zero missing, zero size mismatch, zero SHA-256 mismatch).
  - Zero __pycache__ / *.pyc entries or stale original PACKAGE_SHA256_MANIFEST.csv in public tree.
  - Both PUBLIC_DERIVATIVE_PROVENANCE.json records match actual manifest & sanitized-file hashes
    and keep original_sha256 strictly distinct from public_derivative_sha256.
  - Zero symlinks and zero Windows/Unix local absolute paths across public derivative files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_PATH_RE = re.compile(r"([A-Za-z]:[/\\]|/(?:home|Users)/[^\s\"']+|Zone\.Identifier)", re.IGNORECASE)


def contains_non_ascii_cjk(text: str) -> bool:
    """Return True if text contains Japanese Hiragana, Katakana, or CJK Unified Ideographs."""
    return any(
        0x3040 <= ord(ch) <= 0x30FF or 0x4E00 <= ord(ch) <= 0x9FFF
        for ch in text
    )


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_manifest(base_dir: Path, manifest_rel: str, expected_entries: int | None = None) -> tuple[str, list[Path]]:
    mpath = base_dir / manifest_rel
    assert mpath.is_file(), f"Missing public manifest: {mpath}"
    spath = Path(str(mpath) + ".sha256")
    assert spath.is_file(), f"Missing sidecar sha256: {spath}"

    actual_manifest_sha = sha256_file(mpath)
    recorded_sidecar_sha = spath.read_text(encoding="utf-8").strip().split()[0].lower()
    assert actual_manifest_sha == recorded_sidecar_sha, (
        f"Sidecar SHA-256 mismatch for {mpath}: {actual_manifest_sha} != {recorded_sidecar_sha}"
    )

    rows = list(csv.DictReader(mpath.read_text(encoding="utf-8-sig").splitlines()))
    if expected_entries is not None:
        assert len(rows) == expected_entries, f"Expected {expected_entries} entries in {mpath}, got {len(rows)}"

    checked_paths: list[Path] = []
    for row in rows:
        rel = row["relative_path"]
        assert "__pycache__" not in rel and not rel.endswith(".pyc"), f"Non-portable pyc entry in {mpath}: {rel}"
        fp = base_dir / rel
        assert fp.is_file(), f"Missing file in {mpath}: {fp}"
        assert not fp.is_symlink(), f"Forbidden symlink: {fp}"
        assert fp.stat().st_size == int(row["size_bytes"]), f"Size mismatch for {fp}"
        actual = sha256_file(fp)
        assert actual == row["sha256"].lower(), f"SHA-256 mismatch for {fp}: {actual} != {row['sha256']}"
        checked_paths.append(fp)

    return actual_manifest_sha, checked_paths


def verify_provenance(base_dir: Path, prov_rel: str, manifest_sha: str) -> None:
    ppath = base_dir / prov_rel
    assert ppath.is_file(), f"Missing provenance JSON: {ppath}"
    prov = json.loads(ppath.read_text(encoding="utf-8"))

    assert prov.get("derivative_status") == "sanitized_public_derivative"
    assert prov.get("public_derivative_manifest_sha256") == manifest_sha, (
        f"Provenance manifest hash mismatch in {ppath}"
    )
    assert prov.get("source_manifest_sha256") != manifest_sha, (
        f"Original manifest hash reused as public manifest hash in {ppath}"
    )
    assert "transformation_type" in prov and len(prov["transformation_type"]) >= 1
    assert "public_derivative_generation_date" in prov

    for rec in prov.get("sanitized_files", []):
        rel = rec["relative_path"]
        fp = base_dir / rel
        assert fp.is_file(), f"Missing sanitized file {fp}"
        actual = sha256_file(fp)
        assert actual == rec["public_derivative_sha256"], f"Public hash mismatch for {fp}"
        assert rec["original_sha256"] != rec["public_derivative_sha256"], (
            f"Original hash reused for sanitized file {fp}"
        )


def main() -> int:
    # 0. Verify zero symlinks repository-wide
    symlinks = [p for p in REPO_ROOT.rglob("*") if ".git" not in p.parts and p.is_symlink()]
    assert not symlinks, f"Forbidden symlinks in repo: {symlinks}"

    kit_dir = REPO_ROOT / "code" / "arob2027" / "external_independent_replication_kit_20260913_v1"
    aa4_dir = REPO_ROOT / "data" / "arob2027" / "fixed_context_loop_aa4"

    # 1. Confirm original stale PACKAGE_SHA256_MANIFEST.csv is absent from public kit
    for stale in ("metadata/PACKAGE_SHA256_MANIFEST.csv", "metadata/PACKAGE_SHA256_MANIFEST.csv.sha256"):
        assert not (kit_dir / stale).exists(), f"Stale original manifest still present in public kit: {stale}"

    # 2. Verify public-release manifests
    kit_pub_sha, kit_files = verify_manifest(kit_dir, "metadata/PUBLIC_RELEASE_SHA256_MANIFEST.csv", expected_entries=29)
    kit_pri_sha, _ = verify_manifest(kit_dir, "metadata/PRIMARY_INPUTS_SHA256_MANIFEST.csv", expected_entries=6)
    aa4_pub_sha, aa4_files = verify_manifest(aa4_dir, "PUBLIC_RELEASE_SHA256_MANIFEST.csv", expected_entries=5)

    # 3. Verify provenance metadata (non-circular, distinct hashes)
    verify_provenance(kit_dir, "metadata/PUBLIC_DERIVATIVE_PROVENANCE.json", kit_pub_sha)
    verify_provenance(aa4_dir, "PUBLIC_DERIVATIVE_PROVENANCE.json", aa4_pub_sha)

    # 4. Scan all files in both public derivative dirs for local absolute paths & verify sanitized placeholder invariants
    leaks = []
    for base in (kit_dir, aa4_dir):
        for p in sorted(base.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            txt = p.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(txt.splitlines(), 1):
                if LOCAL_PATH_RE.search(line):
                    leaks.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: [LOCAL_PATH] {line.strip()[:100]}")
    assert not leaks, "Sanitization leaks detected:\n" + "\n".join(leaks[:10])

    # Confirm internal audit/draft metadata fields use neutral public placeholders only (no Japanese characters)
    aa2_lock = json.loads((kit_dir / "primary_inputs" / "aa2_fixed_context_run_lock.json").read_text(encoding="utf-8"))
    assert aa2_lock["inputs"]["collaborator_audit_snapshot"]["path"].startswith("<LOCAL_WORKSPACE>/")
    assert aa2_lock["inputs"]["collaborator_audit_snapshot"]["path"].endswith("/<INTERNAL_AUDIT_MEMO_20260912.md>")
    assert aa2_lock["inputs"]["draft_snapshot"]["path"].startswith("<LOCAL_WORKSPACE>/")
    assert aa2_lock["inputs"]["draft_snapshot"]["path"].endswith("/<INTERNAL_VALIDATION_PLAN_DRAFT_20260912.md>")

    coupled_src = (kit_dir / "primary_inputs" / "fixed_context_coupled_source.py").read_text(encoding="utf-8")
    assert "<INTERNAL_AUDIT_MEMO_20260912.md>" in coupled_src
    assert "<INTERNAL_VALIDATION_PLAN_DRAFT_20260912.md>" in coupled_src
    assert not contains_non_ascii_cjk(coupled_src), "Unexpected CJK characters inside fixed_context_coupled_source.py"

    readme_ja = (kit_dir / "README_FIRST_JA.md").read_text(encoding="utf-8")
    assert "PACKAGE_SHA256_MANIFEST.csv" not in readme_ja, "README_FIRST_JA.md still references PACKAGE_SHA256_MANIFEST.csv"
    assert "PUBLIC_RELEASE_SHA256_MANIFEST.csv" in readme_ja, "README_FIRST_JA.md missing PUBLIC_RELEASE_SHA256_MANIFEST.csv"

    print(f"[PASS] Replication kit PUBLIC_RELEASE_SHA256_MANIFEST.csv ({len(kit_files)} files): sha256={kit_pub_sha}")
    print(f"[PASS] Replication kit PRIMARY_INPUTS_SHA256_MANIFEST.csv (6 files): sha256={kit_pri_sha}")
    print(f"[PASS] AA4 PUBLIC_RELEASE_SHA256_MANIFEST.csv ({len(aa4_files)} files): sha256={aa4_pub_sha}")
    print("[PASS] Zero symlinks, zero .pyc manifest entries, sanitized placeholder invariants, and zero local absolute paths verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
