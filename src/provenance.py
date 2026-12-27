"""Fail-closed protocol hash verification and cached-metrics provenance validation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_locked_config(config_path: Path, hash_path: Path) -> tuple[dict, str]:
    """Fail-closed verification of a locked JSON protocol/config against its .sha256 file.

    Never creates a missing hash file during a locked run.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Locked config missing: {config_path}")
    if not hash_path.exists():
        raise FileNotFoundError(
            f"Locked config hash file missing (fail-closed, will not auto-create): {hash_path}"
        )
    raw = config_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    expected = hash_path.read_text(encoding="utf-8").strip().split()[0]
    if actual != expected:
        raise ValueError(
            f"Locked config SHA-256 mismatch for {config_path.name}: "
            f"expected {expected}, got {actual}"
        )
    return json.loads(raw.decode("utf-8")), actual


def normalize_lud_rel_path(path_str: str) -> str:
    """Strip any machine-local prefix before Common/res/lud/ so public artifacts have no absolute paths."""
    s = str(path_str).replace("\\", "/")
    marker = "Common/res/lud/"
    if marker in s:
        return s.split(marker, 1)[1]
    return s


SCHEMA_VERSION_V2 = "gate2_cache_manifest_v2"


def build_cache_manifest(
    *,
    protocol_sha256: str,
    registry_sha256: str,
    java_evaluator_sha256: str,
    script_sha256: str,
    ludii_commit: str,
    expected_ids: Iterable[str],
    allowed_separators: Iterable[str] = (),
    seed: int,
    csv_sha256: str | None = None,
    extra_files_sha256: dict[str, str] | None = None,
    extra: dict | None = None,
) -> dict:
    exp_list = sorted(set(str(x) for x in expected_ids))
    sep_list = sorted(set(str(x) for x in allowed_separators))
    m: dict = {
        "schema_version": SCHEMA_VERSION_V2,
        "protocol_sha256": protocol_sha256,
        "registry_sha256": registry_sha256,
        "java_evaluator_sha256": java_evaluator_sha256,
        "script_sha256": script_sha256,
        "ludii_commit": ludii_commit,
        "seed": int(seed),
        "n_expected_ids": len(exp_list),
        "expected_ids_sha256": hashlib.sha256("\n".join(exp_list).encode("utf-8")).hexdigest(),
        "allowed_separate_comparators": sep_list,
    }
    if csv_sha256:
        m["csv_sha256"] = csv_sha256
    if extra_files_sha256:
        m["extra_files_sha256"] = dict(extra_files_sha256)
    if extra:
        m.update(extra)
    return m


def validate_cached_metrics(
    csv_path: Path,
    manifest_path: Path,
    expected_manifest: dict,
    expected_ids: Iterable[str],
    allowed_separators: Iterable[str] = (),
    extra_files: dict[str, Path] | None = None,
) -> pd.DataFrame:
    """Validate a cached playout CSV against its mandatory v2 provenance manifest and exact ID set.

    Fails closed (raises FileNotFoundError/ValueError) on missing manifest, legacy/missing
    schema_version, missing or mismatched csv_sha256 / script_sha256 / seed / extra_files_sha256,
    duplicate ID, missing ID, or unexpected ID.
    """
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise FileNotFoundError(f"Cached metrics CSV missing or empty: {csv_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Cached metrics provenance manifest missing (fail-closed): {manifest_path}"
        )
    stored = json.loads(manifest_path.read_text(encoding="utf-8"))
    if stored.get("schema_version") != SCHEMA_VERSION_V2:
        raise ValueError(
            f"Manifest schema_version must be {SCHEMA_VERSION_V2!r} for {csv_path.name}: "
            f"got {stored.get('schema_version')!r}"
        )
    required_keys = [
        "schema_version",
        "protocol_sha256",
        "registry_sha256",
        "java_evaluator_sha256",
        "script_sha256",
        "ludii_commit",
        "seed",
        "expected_ids_sha256",
    ]
    for k in required_keys:
        if k not in stored or stored.get(k) != expected_manifest.get(k):
            raise ValueError(
                f"Cache provenance mismatch on '{k}' for {csv_path.name}: "
                f"cached={stored.get(k)!r}, current={expected_manifest.get(k)!r}"
            )
    stored_csv_sha = stored.get("csv_sha256")
    if not isinstance(stored_csv_sha, str) or len(stored_csv_sha) != 64:
        raise ValueError(
            f"Mandatory 'csv_sha256' missing or invalid in v2 manifest for {csv_path.name}: {stored_csv_sha!r}"
        )
    actual_csv_sha = sha256_file(csv_path)
    if stored_csv_sha != actual_csv_sha:
        raise ValueError(
            f"Cached CSV content SHA-256 mismatch for {csv_path.name}: "
            f"manifest={stored_csv_sha!r}, actual={actual_csv_sha!r}"
        )

    if extra_files:
        stored_extra = stored.get("extra_files_sha256")
        if not isinstance(stored_extra, dict):
            raise ValueError(
                f"Mandatory 'extra_files_sha256' missing in v2 manifest for {csv_path.name}"
            )
        for fname, fpath in extra_files.items():
            if not fpath.exists() or fpath.stat().st_size == 0:
                raise FileNotFoundError(f"Reused extra cache file missing or empty: {fpath}")
            exp_sha = stored_extra.get(fname)
            if not isinstance(exp_sha, str) or len(exp_sha) != 64:
                raise ValueError(
                    f"Missing or invalid SHA-256 for extra cache file '{fname}' in {manifest_path.name}"
                )
            act_sha = sha256_file(fpath)
            if exp_sha != act_sha:
                raise ValueError(
                    f"Extra cache file SHA-256 mismatch for '{fname}': "
                    f"manifest={exp_sha!r}, actual={act_sha!r}"
                )

    df = pd.read_csv(csv_path)
    if "instance_id" not in df.columns:
        raise ValueError(f"Cached CSV {csv_path.name} missing required 'instance_id' column")
    ids = df["instance_id"].astype(str).tolist()
    if len(ids) != len(set(ids)):
        dups = sorted({x for x in ids if ids.count(x) > 1})
        raise ValueError(f"Duplicate instance_id(s) in {csv_path.name}: {dups[:5]}")

    id_set = set(ids)
    exp_set = set(str(x) for x in expected_ids)
    sep_set = set(str(x) for x in allowed_separators)
    missing = sorted(exp_set - id_set)
    unexpected = sorted(id_set - exp_set - sep_set)
    if missing:
        raise ValueError(
            f"Missing {len(missing)} expected instance_id(s) in {csv_path.name}: {missing[:5]}"
        )
    if unexpected:
        raise ValueError(
            f"Unexpected {len(unexpected)} instance_id(s) in {csv_path.name}: {unexpected[:5]}"
        )
    return df
