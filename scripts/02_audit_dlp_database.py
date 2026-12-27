#!/usr/bin/env python3
"""Audit the DLP SQL database and .lud corpus for Gate 0B.

Produces:
  - data/processed/table_row_counts.csv
  - data/processed/ruleset_registry.csv
  - data/processed/missingness_report.csv
  - data/processed/historical_evidence_audit.csv
  - data/processed/pilot_sample.csv
  - data/processed/dlp_audit_summary.json
"""
from __future__ import annotations

import csv
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dlp_parser import extract_lud_section, load_mysql_dump_to_sqlite, strip_lud_comments

RAW_REPO = ROOT / "data" / "raw" / "dlp_gamedatabase"
SQL_PATH = RAW_REPO / "database" / "ludiiGames.sql"
SQLITE_PATH = ROOT / "data" / "raw" / "dlp_sqlite.db"
GAMES_DIR = RAW_REPO / "games"
PROC_DIR = ROOT / "data" / "processed"


def normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def signed_year(val: str | None, bc_flag: str | None) -> int | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.startswith("0000"):
        return None
    m = re.match(r"^(\d{1,4})", s)
    if not m:
        return None
    y = int(m.group(1))
    if y == 0:
        return None
    if bc_flag in ("1", "true", "True"):
        return -abs(y)
    return y


def parse_lud_players(clean_text: str) -> int | None:
    m_int = re.search(r"\(\s*players\s+([0-9]+)\s*\)", clean_text)
    if m_int:
        return int(m_int.group(1))
    sec = extract_lud_section(clean_text, "players")
    if sec:
        n_player_objs = len(re.findall(r"\(\s*player\b", sec))
        if n_player_objs > 0:
            return n_player_objs
    return None


def index_lud_files(games_dir: Path) -> tuple[dict[str, Path], list[dict[str, object]]]:
    by_norm: dict[str, Path] = {}
    lud_records: list[dict[str, object]] = []
    for p in sorted(games_dir.rglob("*.lud")):
        rel = p.relative_to(games_dir)
        text = p.read_text(encoding="utf-8", errors="replace")
        clean_text = strip_lud_comments(text)
        m_name = re.search(r'\(\s*game\s+"([^"]+)"', clean_text)
        game_name = m_name.group(1) if m_name else p.stem
        players = parse_lud_players(clean_text)
        has_start = extract_lud_section(text, "start") is not None
        has_play = extract_lud_section(text, "play") is not None
        has_end = extract_lud_section(text, "end") is not None
        has_equip = extract_lud_section(text, "equipment") is not None
        has_placeholder = "[#]" in clean_text
        n_rulesets = len(re.findall(r'\(\s*ruleset\s+"', clean_text))
        rec = {
            "lud_rel_path": str(rel),
            "top_folder": rel.parts[0] if len(rel.parts) > 1 else "",
            "sub_folder": "/".join(rel.parts[:-1]),
            "lud_game_name": game_name,
            "players": players,
            "has_equipment": has_equip,
            "has_start": has_start,
            "has_play": has_play,
            "has_end": has_end,
            "has_incomplete_placeholder": has_placeholder,
            "embedded_rulesets": n_rulesets,
            "size_bytes": p.stat().st_size,
        }
        lud_records.append(rec)
        by_norm[normalize_name(game_name)] = p
        by_norm[normalize_name(p.stem)] = p
    return by_norm, lud_records


def main() -> None:
    if not SQL_PATH.exists():
        raise SystemExit(f"Missing {SQL_PATH}; run scripts/01_acquire_data.py first.")
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    counts = load_mysql_dump_to_sqlite(SQL_PATH, SQLITE_PATH)

    # Write table_row_counts.csv
    with (PROC_DIR / "table_row_counts.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["table_name", "row_count"])
        w.writeheader()
        for t, c in sorted(counts.items()):
            w.writerow({"table_name": t, "row_count": c})

    lud_by_norm, lud_records = index_lud_files(GAMES_DIR)

    conn = sqlite3.connect(SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    games = {r["Id"]: dict(r) for r in cur.execute("SELECT * FROM Games")}
    rulesets = [dict(r) for r in cur.execute("SELECT * FROM GameRulesets")]
    rs_types = {r["Id"]: r["Name"] for r in cur.execute("SELECT * FROM RulesetTypes")}
    ev_types = {r["Id"]: r["EvidenceType"] for r in cur.execute("SELECT * FROM EvidenceTypes")}
    cats = {r["Id"]: r["Category"] for r in cur.execute("SELECT * FROM Categories")}
    regions = {r["id"]: (r["Region"], r["Continent"]) for r in cur.execute("SELECT * FROM Regions")}

    game_cats: dict[str, list[str]] = defaultdict(list)
    for r in cur.execute("SELECT GameId, CategoryId FROM GameCategories"):
        if r["CategoryId"] in cats:
            game_cats[r["GameId"]].append(cats[r["CategoryId"]])

    game_regions: dict[str, list[str]] = defaultdict(list)
    for r in cur.execute("SELECT GameId, RegionId FROM GameRegions"):
        if r["RegionId"] in regions:
            game_regions[r["GameId"]].append(regions[r["RegionId"]][0])

    rs_regions: dict[str, list[str]] = defaultdict(list)
    for r in cur.execute("SELECT RulesetId, RegionId FROM RulesetRegions"):
        if r["RegionId"] in regions:
            rs_regions[r["RulesetId"]].append(regions[r["RegionId"]][0])

    game_sources: dict[str, int] = Counter()
    for r in cur.execute("SELECT GameId FROM GameSources"):
        game_sources[r["GameId"]] += 1

    ev_sources: dict[str, int] = Counter()
    for r in cur.execute("SELECT EvidenceId FROM EvidenceSources"):
        ev_sources[r["EvidenceId"]] += 1

    parents_by_child: dict[str, list[str]] = defaultdict(list)
    children_by_parent: dict[str, list[str]] = defaultdict(list)
    for r in cur.execute("SELECT ParentId, ChildId FROM MatchGamePairings"):
        parents_by_child[r["ChildId"]].append(r["ParentId"])
        children_by_parent[r["ParentId"]].append(r["ChildId"])

    evidence_rows = [dict(r) for r in cur.execute("SELECT * FROM Evidence")]

    ev_by_game: dict[str, list[dict]] = defaultdict(list)
    ev_by_game_unassigned: dict[str, list[dict]] = defaultdict(list)
    ev_by_rs: dict[str, list[dict]] = defaultdict(list)
    for ev in evidence_rows:
        if ev["GameId"]:
            ev_by_game[ev["GameId"]].append(ev)
            if not ev["RulesetId"]:
                ev_by_game_unassigned[ev["GameId"]].append(ev)
        if ev["RulesetId"]:
            ev_by_rs[ev["RulesetId"]].append(ev)

    # 1. Historical evidence audit
    ev_audit_rows = []
    ev_stats = Counter()
    for ev in evidence_rows:
        ds = signed_year(ev["DateStart"], ev["DateStartBC"])
        de = signed_year(ev["DateEnd"], ev["DateEndBC"])
        if ds is not None and de is not None:
            if ds == de:
                date_precision = "point_year"
            else:
                date_precision = "interval_uncertain"
        elif ds is not None or de is not None:
            date_precision = "single_bound_only"
        else:
            date_precision = "missing_date"
        span = (de - ds) if (ds is not None and de is not None) else ""
        has_rules_text = bool((ev["Rules"] or "").strip())
        has_source = ev_sources[ev["Id"]] > 0
        ev_stats[f"precision:{date_precision}"] += 1
        ev_stats[f"type:{ev_types.get(ev['TypeId'], 'UNKNOWN')}"] += 1
        ev_stats[f"verified:{ev['Verified']}"] += 1
        if has_rules_text:
            ev_stats["has_rules_text"] += 1
        if has_source:
            ev_stats["has_source"] += 1

        ev_audit_rows.append(
            {
                "evidence_id": ev["Id"],
                "game_id": ev["GameId"] or "",
                "ruleset_id": ev["RulesetId"] or "",
                "evidence_type": ev_types.get(ev["TypeId"], "UNKNOWN"),
                "date_start_signed": "" if ds is None else ds,
                "date_end_signed": "" if de is None else de,
                "date_span_years": span,
                "date_precision": date_precision,
                "has_location": str(bool((ev["Location"] or "").strip())).lower(),
                "has_kml": str(bool((ev["KML"] or "").strip())).lower(),
                "has_attested_rules_text": str(has_rules_text).lower(),
                "source_count": ev_sources[ev["Id"]],
                "confidence_multiplier": ev["ConfidenceMultiplier"] or "",
                "verified": ev["Verified"] or "",
            }
        )

    with (PROC_DIR / "historical_evidence_audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ev_audit_rows[0].keys()))
        w.writeheader()
        w.writerows(ev_audit_rows)

    # 2. Ruleset registry
    lud_rec_by_path = {r["lud_rel_path"]: r for r in lud_records}
    rs_registry_rows = []
    rs_type_counts = Counter()
    games_with_lud = set()
    games_with_start = set()
    for rs in rulesets:
        gid = rs["GameId"]
        g = games.get(gid, {})
        gname = g.get("Name", "")
        lud_path = lud_by_norm.get(normalize_name(gname)) or lud_by_norm.get(normalize_name(rs["Name"]))
        lud_rel = str(lud_path.relative_to(GAMES_DIR)) if lud_path else ""
        lud_info = lud_rec_by_path.get(lud_rel, {})
        if lud_path:
            games_with_lud.add(gid)
            if lud_info.get("has_start"):
                games_with_start.add(gid)

        evs = ev_by_rs.get(rs["Id"], []) or ev_by_game_unassigned.get(gid, [])
        yrs = []
        for ev in evs:
            for y in (
                signed_year(ev["DateStart"], ev["DateStartBC"]),
                signed_year(ev["DateEnd"], ev["DateEndBC"]),
            ):
                if y is not None:
                    yrs.append(y)
        earliest = min(yrs) if yrs else ""
        latest = max(yrs) if yrs else ""
        rtype = rs_types.get(rs["Type"], f"Type_{rs['Type']}")
        rs_type_counts[rtype] += 1

        rs_registry_rows.append(
            {
                "ruleset_id": rs["Id"],
                "game_id": gid,
                "game_name": gname,
                "ruleset_name": rs["Name"] or "",
                "ruleset_type": rtype,
                "is_dlp_game": g.get("DLPGame", ""),
                "is_public_game": g.get("PublicGame", ""),
                "is_wishlist_game": g.get("WishlistGame", ""),
                "is_wishlist_ruleset": rs.get("WishlistRuleset", ""),
                "self_contained": rs.get("SelfContained", ""),
                "categories": ";".join(sorted(set(game_cats.get(gid, [])))),
                "regions": ";".join(sorted(set(rs_regions.get(rs["Id"], []) or game_regions.get(gid, [])))),
                "evidence_count_ruleset": len(ev_by_rs.get(rs["Id"], [])),
                "evidence_count_game": len(ev_by_game.get(gid, [])),
                "earliest_evidence_year": earliest,
                "latest_evidence_year": latest,
                "has_parent_lineage": str(bool(parents_by_child.get(gid))).lower(),
                "has_child_lineage": str(bool(children_by_parent.get(gid))).lower(),
                "bgg_id": g.get("BGGId") or "",
                "has_lud_file": str(bool(lud_path)).lower(),
                "lud_rel_path": lud_rel,
                "lud_players": lud_info.get("players", ""),
                "lud_has_start": str(bool(lud_info.get("has_start"))).lower() if lud_path else "false",
            }
        )

    with (PROC_DIR / "ruleset_registry.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs_registry_rows[0].keys()))
        w.writeheader()
        w.writerows(rs_registry_rows)

    # 3. Missingness / completeness report (Game level & Ruleset level)
    n_games = len(games)
    n_dlp_games = sum(1 for g in games.values() if g.get("DLPGame") == "1")
    n_public_games = sum(1 for g in games.values() if g.get("PublicGame") == "1")
    n_wishlist_games = sum(1 for g in games.values() if g.get("WishlistGame") == "1")

    def pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 2) if den else 0.0

    miss_rows = []

    def add_metric(level: str, field: str, non_missing: int, total: int, note: str) -> None:
        miss_rows.append(
            {
                "entity_level": level,
                "field_or_criterion": field,
                "non_missing_count": non_missing,
                "missing_count": total - non_missing,
                "total_count": total,
                "completeness_pct": pct(non_missing, total),
                "missingness_pct": pct(total - non_missing, total),
                "notes": note,
            }
        )

    add_metric("Games", "DLPGame == 1", n_dlp_games, n_games, "Flagged as Digital Ludeme Project traditional/core game")
    add_metric("Games", "PublicGame == 1", n_public_games, n_games, "Publicly listed in DLP DB")
    add_metric("Games", "WishlistGame == 0 (not wishlist)", n_games - n_wishlist_games, n_games, "Implemented/documented vs wishlist placeholder")
    add_metric("Games", "Matched to .lud file in games/", len(games_with_lud), n_games, "Name-matched to executable .lud in GameDatabase/games/")
    add_metric("Games", "Matched .lud with (start ...) block", len(games_with_start), n_games, "Initial setup reconstructable from .lud")
    add_metric("Games", "Has >=1 Category (GameCategories)", sum(1 for gid in games if game_cats.get(gid)), n_games, "Game category taxonomy")
    add_metric("Games", "Has >=1 Region (GameRegions)", sum(1 for gid in games if game_regions.get(gid)), n_games, "Geographic region linkage")
    add_metric("Games", "Has >=1 Evidence row", sum(1 for gid in games if ev_by_game.get(gid)), n_games, "Historical/ethnographic/archaeological evidence")
    add_metric("Games", "Has >=1 dated Evidence row", sum(1 for gid in games if any(signed_year(e["DateStart"], e["DateStartBC"]) is not None or signed_year(e["DateEnd"], e["DateEndBC"]) is not None for e in ev_by_game.get(gid, []))), n_games, "At least one dated evidence record (observation window, not origin/extinction)")
    add_metric("Games", "Has >=1 Source (GameSources)", sum(1 for gid in games if game_sources.get(gid, 0) > 0), n_games, "Bibliographic source linked directly to game")
    add_metric("Games", "Has Lineage link (MatchGamePairings)", sum(1 for gid in games if parents_by_child.get(gid) or children_by_parent.get(gid)), n_games, "Parent/child variant pairing in MatchGamePairings")
    add_metric("Games", "Has BGGId (BoardGameGeek cross-ID)", sum(1 for g in games.values() if (g.get("BGGId") or "").strip() not in ("", "0")), n_games, "Modern BGG linkage (NOT historical survival)")
    add_metric("Games", "Has non-empty knownAliases", sum(1 for g in games.values() if (g.get("knownAliases") or "").strip()), n_games, "Synonym/alias tracking (duplicate invention risk)")

    n_rs = len(rulesets)
    add_metric("GameRulesets", "Has >=1 direct Evidence row", sum(1 for rs in rulesets if ev_by_rs.get(rs["Id"])), n_rs, "Evidence attached specifically to ruleset")
    add_metric("GameRulesets", "Has >=1 Region (RulesetRegions)", sum(1 for rs in rulesets if rs_regions.get(rs["Id"])), n_rs, "Ruleset-specific region")
    add_metric("GameRulesets", "RulesetType in (Observed, Described)", rs_type_counts.get("Observed", 0) + rs_type_counts.get("Described", 0), n_rs, "Directly observed or historically described rulesets")
    add_metric("GameRulesets", "RulesetType in (Incomplete, Suggested, Scholarly)", rs_type_counts.get("Incomplete", 0) + rs_type_counts.get("Suggested", 0) + rs_type_counts.get("Scholarly", 0), n_rs, "Incomplete or reconstructed/suggested rulesets")

    n_lud = len(lud_records)
    add_metric("LudFiles", "2-player games (players == 2)", sum(1 for r in lud_records if r["players"] == 2), n_lud, "Directly parsed from (players N)")
    add_metric("LudFiles", "Has (equipment ...) block", sum(1 for r in lud_records if r["has_equipment"]), n_lud, "Board/piece specification present")
    add_metric("LudFiles", "Has (start ...) block", sum(1 for r in lud_records if r["has_start"]), n_lud, "Explicit initial placement block present")
    add_metric("LudFiles", "Has (play ...) and (end ...) blocks", sum(1 for r in lud_records if r["has_play"] and r["has_end"]), n_lud, "Core rule blocks present")
    add_metric("LudFiles", "Complete executable (no [#] placeholder)", sum(1 for r in lud_records if not r["has_incomplete_placeholder"]), n_lud, "Excludes incomplete reconstruction stubs containing [#]")

    with (PROC_DIR / "missingness_report.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(miss_rows[0].keys()))
        w.writeheader()
        w.writerows(miss_rows)

    # 4. Pre-specified stratified pilot sample of traditional 2-player board strategy games
    pilot_targets = [
        ("Shogi", "Shogi family", "Asymmetric initial setup (bishop-left, rook-right), drops, promotion, 9x9 square grid"),
        ("Chu Shogi", "Shogi family", "Large historical shogi (12x12), multiple asymmetric pairs, no drops"),
        ("Chess", "Chess family", "Asymmetric king/queen placement on 8x8 square grid, castling, en passant"),
        ("Xiangqi", "Chess family", "Symmetric initial setup on 9x10 intersection grid with river/palace"),
        ("Makruk", "Chess family", "Thai chess (8x8), asymmetric king/queen across players, close chaturanga relative"),
        ("Go", "Territory / Go family", "Empty 19x19 intersection start, minimal rules, enormous state/search space (H5 anchor)"),
        ("English Draughts", "Draughts / Checkers family", "Symmetric diagonal-only movement on 8x8, forced capture, king promotion"),
        ("Oware", "Mancala / Sowing family", "2x6 pits sowing mechanics, distinct physical manipulation & externalized count (separate stratum)"),
        ("Hnefatafl", "Tafl / Hunt family", "Asymmetric roles (king+defenders vs attackers), symmetric 11x11 board"),
        ("Nine Men's Morris", "Line / Mill family", "Non-grid concentric graph board, placement + movement + capture phases"),
        ("Alquerque", "War / Leap family", "5x5 diagonal-augmented grid, ancestor of draughts"),
        ("Hex", "Connection family", "Modern mathematical control (11x11 rhombic hex grid), ultra-low rule load, high strategic depth (H5 control)"),
    ]

    pilot_rows = []
    for target_name, family, rationale in pilot_targets:
        lud_p = lud_by_norm.get(normalize_name(target_name))
        # fallback substring search if exact norm misses
        if lud_p is None:
            for r in lud_records:
                if normalize_name(r["lud_game_name"]) == normalize_name(target_name):
                    lud_p = GAMES_DIR / str(r["lud_rel_path"])
                    break
        matched_game = None
        for g in games.values():
            if normalize_name(g["Name"]) == normalize_name(target_name):
                matched_game = g
                break
        lud_rel = str(lud_p.relative_to(GAMES_DIR)) if lud_p else ""
        lud_info = lud_rec_by_path.get(lud_rel, {})
        gid = matched_game["Id"] if matched_game else ""
        pilot_rows.append(
            {
                "pilot_game": target_name,
                "family_stratum": family,
                "equipment_stratum": "sowing_pits" if "Mancala" in family else ("graph_non_grid" if "Morris" in target_name else "grid_or_hex_board"),
                "found_in_sql": str(matched_game is not None).lower(),
                "sql_game_id": gid,
                "sql_dlp_flag": matched_game["DLPGame"] if matched_game else "",
                "sql_evidence_count": len(ev_by_game.get(gid, [])) if gid else 0,
                "found_lud": str(lud_p is not None).lower(),
                "lud_rel_path": lud_rel,
                "lud_players": lud_info.get("players", ""),
                "lud_has_start": str(bool(lud_info.get("has_start"))).lower() if lud_p else "false",
                "lud_size_bytes": lud_info.get("size_bytes", ""),
                "inclusion_status": "INCLUDED" if lud_p else "MISSING_LUD",
                "selection_rationale": rationale,
            }
        )

    with (PROC_DIR / "pilot_sample.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pilot_rows[0].keys()))
        w.writeheader()
        w.writerows(pilot_rows)

    summary = {
        "sql_dump_generation_note": "2022-07-28 phpMyAdmin dump from Ludeme/GameDatabase",
        "total_tables": len(counts),
        "total_games_sql": n_games,
        "dlp_games_sql": n_dlp_games,
        "public_games_sql": n_public_games,
        "wishlist_games_sql": n_wishlist_games,
        "total_rulesets_sql": n_rs,
        "ruleset_types": dict(rs_type_counts),
        "total_evidence_sql": len(evidence_rows),
        "evidence_stats": dict(ev_stats),
        "total_lud_files": n_lud,
        "lud_complete_no_placeholder": sum(1 for r in lud_records if not r["has_incomplete_placeholder"]),
        "lud_incomplete_stubs": sum(1 for r in lud_records if r["has_incomplete_placeholder"]),
        "lud_2p_files": sum(1 for r in lud_records if r["players"] == 2),
        "lud_with_start_files": sum(1 for r in lud_records if r["has_start"]),
        "games_sql_matched_to_lud": len(games_with_lud),
        "games_sql_matched_with_start": len(games_with_start),
        "match_game_pairings_rows": counts.get("MatchGamePairings", 0),
        "pilot_included_count": sum(1 for r in pilot_rows if r["inclusion_status"] == "INCLUDED"),
        "pilot_total_targets": len(pilot_rows),
    }
    (PROC_DIR / "dlp_audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
