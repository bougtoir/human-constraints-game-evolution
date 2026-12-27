#!/usr/bin/env python3
"""Acquire and persist the Digital Ludeme Project (DLP) Database snapshot.

Downloads the official MIT-licensed Ludeme/GameDatabase repository into
data/raw/dlp_gamedatabase/ (excluded from git; persisted locally), verifies
checksums, and writes data/processed/source_manifest.csv and
data/processed/data_inventory.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
REPO_URL = "https://github.com/Ludeme/GameDatabase.git"
PINNED_COMMIT = "e6080396d76e29504167c29e7f35d76fa6bbbcb3"
PORTAL_URL = "https://ludii.games/downloads/database.zip"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_portal_url(timeout: int = 8) -> tuple[str, str]:
    try:
        req = urllib.request.Request(
            PORTAL_URL,
            method="HEAD",
            headers={"User-Agent": "Gate0Feasibility/0.1"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return "REACHABLE", f"HTTP {resp.status}"
    except Exception as exc:
        return "UNREACHABLE_FROM_VM", f"{type(exc).__name__}: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Acquire DLP GameDatabase snapshot.")
    parser.add_argument("--skip-portal-check", action="store_true")
    parser.add_argument(
        "--allow-unpinned",
        action="store_true",
        help="Allow a checkout whose HEAD differs from PINNED_COMMIT.",
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    portal_status, portal_note = ("SKIPPED", "skipped by flag")
    if not args.skip_portal_check:
        portal_status, portal_note = check_portal_url()

    repo_dir = RAW_DIR / "dlp_gamedatabase"
    if not (repo_dir / ".git").exists():
        tmp_dir = RAW_DIR / ".dlp_gamedatabase_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(["git", "-C", str(tmp_dir), "init"], check=True)
            subprocess.run(
                ["git", "-C", str(tmp_dir), "remote", "add", "origin", REPO_URL],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(tmp_dir), "fetch", "--depth", "1", "origin", PINNED_COMMIT],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(tmp_dir), "checkout", "--detach", "FETCH_HEAD"],
                check=True,
            )
            if repo_dir.exists():
                shutil.rmtree(repo_dir)
            tmp_dir.rename(repo_dir)
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            raise

    commit_sha = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True
    ).strip()
    if not args.allow_unpinned and commit_sha != PINNED_COMMIT:
        raise SystemExit(
            f"Checkout commit mismatch in {repo_dir}: found {commit_sha}, "
            f"expected pinned commit {PINNED_COMMIT}. "
            "Pass --allow-unpinned to override."
        )
    commit_date = subprocess.check_output(
        ["git", "-C", str(repo_dir), "show", "-s", "--format=%cI", "HEAD"], text=True
    ).strip()

    db_zip = repo_dir / "database" / "database.zip"
    extract_dir = RAW_DIR / "dlp_database_extracted"
    if db_zip.exists() and not extract_dir.exists():
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(db_zip, "r") as zf:
            zf.extractall(extract_dir)

    acquired_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Source manifest
    manifest_rows = [
        {
            "source_id": "dlp_portal_database_zip",
            "name": "DLP Portal database.zip (primary listed URL)",
            "url": PORTAL_URL,
            "version_or_commit": "1.3.14 (per download.php)",
            "acquired_utc": acquired_utc,
            "status": portal_status,
            "local_path": "",
            "size_bytes": "",
            "sha256": "",
            "license": "DLP Database (see Browne et al. 2023 ORE / MIT in GitHub mirror); Ludii software is CC BY-NC-ND 4.0",
            "redistribution_policy": "do_not_commit_third_party_raw_to_git",
            "citation": "Browne C, Stephenson M, Crist W (2023) Open Research Europe 3:164. doi:10.12688/openreseurope.16524.1",
            "notes": portal_note,
        },
        {
            "source_id": "dlp_github_gamedatabase",
            "name": "Official Digital Ludeme Project GitHub GameDatabase",
            "url": "https://github.com/Ludeme/GameDatabase",
            "version_or_commit": f"{commit_sha} ({commit_date})",
            "acquired_utc": acquired_utc,
            "status": "ACQUIRED_LOCAL_RAW",
            "local_path": str(repo_dir.relative_to(ROOT)),
            "size_bytes": str(db_zip.stat().st_size if db_zip.exists() else 0),
            "sha256": sha256_file(db_zip) if db_zip.exists() else "",
            "license": "MIT License (Copyright 2022 Digital Ludeme Project; distinct from Ludii software CC BY-NC-ND 4.0)",
            "redistribution_policy": "excluded_from_git_via_gitignore_reacquire_via_script",
            "citation": "Browne C, Stephenson M, Crist W (2023) Open Research Europe 3:164. doi:10.12688/openreseurope.16524.1",
            "notes": "Contains database/database.zip, database/ludiiGames.sql, database/DLP_Database_Guide.pdf, database/regions/, and games/*.lud",
        },
        {
            "source_id": "ludii_software_repo",
            "name": "Ludii General Game System (software reference only)",
            "url": "https://github.com/Ludeme/Ludii",
            "version_or_commit": "v1.3.14 (not cloned in Gate 0)",
            "acquired_utc": acquired_utc,
            "status": "LICENSE_AUDITED_NOT_BUNDLED",
            "local_path": "",
            "size_bytes": "",
            "sha256": "",
            "license": "CC BY-NC-ND 4.0 (non-commercial, no derivatives)",
            "redistribution_policy": "never_redistribute_or_modify_without_permission",
            "citation": "Piette E et al. (2020) ECAI 2020. doi:10.3233/FAIA200120",
            "notes": "Keep strictly separated from MIT-licensed GameDatabase; use official unmodified JAR/API in Gate 1 if needed.",
        },
    ]

    manifest_path = PROC_DIR / "source_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    # Data inventory of raw artifacts
    inv_rows = []
    key_files = [
        ("database_zip", repo_dir / "database" / "database.zip", "archive"),
        ("ludii_games_sql", repo_dir / "database" / "ludiiGames.sql", "mysql_dump"),
        ("dlp_guide_pdf", repo_dir / "database" / "DLP_Database_Guide.pdf", "documentation"),
        ("dlp_license", repo_dir / "LICENSE", "license"),
    ]
    for item_id, path, kind in key_files:
        if path.exists():
            inv_rows.append(
                {
                    "artifact_id": item_id,
                    "kind": kind,
                    "relative_path": str(path.relative_to(ROOT)),
                    "exists": "true",
                    "file_count": 1,
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "notes": f"commit={commit_sha[:12]}",
                }
            )

    lud_files = sorted((repo_dir / "games").rglob("*.lud")) if (repo_dir / "games").exists() else []
    lud_total_bytes = sum(p.stat().st_size for p in lud_files)
    inv_rows.append(
        {
            "artifact_id": "lud_game_descriptions",
            "kind": "lud_corpus",
            "relative_path": str((repo_dir / "games").relative_to(ROOT)),
            "exists": str((repo_dir / "games").exists()).lower(),
            "file_count": len(lud_files),
            "size_bytes": lud_total_bytes,
            "sha256": hashlib.sha256(
                "\n".join(str(p.relative_to(repo_dir)) for p in lud_files).encode()
            ).hexdigest(),
            "notes": "sha256 over sorted relative path list of .lud files",
        }
    )

    kml_files = sorted((repo_dir / "database" / "regions").rglob("*.kml")) if (repo_dir / "database" / "regions").exists() else []
    inv_rows.append(
        {
            "artifact_id": "region_kml_files",
            "kind": "geospatial_kml",
            "relative_path": str((repo_dir / "database" / "regions").relative_to(ROOT)),
            "exists": str((repo_dir / "database" / "regions").exists()).lower(),
            "file_count": len(kml_files),
            "size_bytes": sum(p.stat().st_size for p in kml_files),
            "sha256": hashlib.sha256(
                "\n".join(str(p.relative_to(repo_dir)) for p in kml_files).encode()
            ).hexdigest(),
            "notes": "sha256 over sorted relative path list of .kml files",
        }
    )

    inv_path = PROC_DIR / "data_inventory.csv"
    with inv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(inv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(inv_rows)

    print(f"Acquired GameDatabase commit {commit_sha[:12]} ({commit_date})")
    print(f"Portal check: {portal_status} ({portal_note})")
    print(f"Found {len(lud_files)} .lud files, {len(kml_files)} .kml files")
    print(f"Wrote {manifest_path} and {inv_path}")


if __name__ == "__main__":
    main()
