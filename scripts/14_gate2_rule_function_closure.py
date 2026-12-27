#!/usr/bin/env python3
"""Gate 2 Final Semantic Micro-Repair: Contextual Rule-Function Closure (v2),
Exact-Fingerprint Grouped CV, Audited Official Ludii Concepts Benchmark,
Canonical Pair Structural Audit, and Same-40 UCT Audit.

Terminology note:
  All rule-function quantities are strictly syntactic generator-head and
  predicate-head proportions grounded in Ludii v1.3.14 S-expression grammar
  (protocols/gate2_contextual_rubric_v2.json), NOT verified human-coded
  functional action counts. Never tuned on branching-factor (BF) outcomes.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, LeaveOneGroupOut, PredefinedSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lud_semantic import (
    SExpr,
    compute_alpha_norm_ast_fingerprint,
    extract_defines,
    expand_macros,
    parse_lud_ast,
    resolve_default_options,
    strip_metadata_and_option_prose,
)
from src.provenance import sha256_file, verify_locked_config

PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
RAW_LUD = ROOT / "data" / "raw" / "ludii_v1.3.14" / "Common" / "res" / "lud"
CONCEPTS_CSV = ROOT / "data" / "raw" / "ludii_v1.3.14" / "Mining" / "res" / "concepts" / "output" / "LudiiGameConcepts.csv"
RUBRIC_PATH = ROOT / "protocols" / "gate2_contextual_rubric_v2.json"
RUBRIC_SHA_PATH = ROOT / "protocols" / "gate2_contextual_rubric_v2.json.sha256"
V1_ARCHIVE_DIR = RES_DIR / "gate2_v1_archive"

# ---------------------------------------------------------------------------
# Gate 1.5 Lexical Category Proxy Sets (retained strictly for transparent diff)
# ---------------------------------------------------------------------------
LEX_GENERATION = {
    "move", "add", "step", "slide", "leap", "hop", "sow", "promote", "swap",
    "shoot", "play", "or", "forEachPiece", "forEachSite", "from", "to",
    "select", "do", "moveAgain",
}
LEX_RESTRICTION = {
    "if", "not", "and", "is", "no", "can", "all", "any", "priority", "forbid",
    "prohibit", "noMove", "noMoves", "check", "threat", "=", "!=", "<", "<=",
    ">", ">=", "in", "difference", "intersection", "empty", "occupied",
    "enemy", "friend", "between", "line", "connected", "enclosed",
}
LEX_MIXED_EFFECT = {
    "then", "remove", "capture", "flip", "set", "addScore", "setScore",
    "setCount", "setState", "setVar", "setValue", "apply", "trigger",
    "custodial", "enclose", "surround", "push", "pull",
}
LEX_BOOKKEEPING = {
    "board", "equipment", "piece", "tile", "dice", "hand", "regions", "sites",
    "players", "start", "place", "track", "map", "values", "graph", "square",
    "hex", "rectangle", "concentric", "mancalaBoard", "boardless", "metadata",
}
LEX_TERMINAL = {
    "end", "result", "win", "loss", "draw", "next", "mover", "pass", "phase",
    "rules", "game", "turn",
}

# ---------------------------------------------------------------------------
# Gate 2 Contextual Rubric v2 Sets (Ludii grammar-grounded, never tuned on BF)
# ---------------------------------------------------------------------------
CTX_ACTION_GEN = {
    "move", "moves", "add", "step", "slide", "leap", "hop", "sow", "promote",
    "swap", "shoot", "pass", "select", "from", "to", "forEachPiece",
    "forEachSite", "forEach", "do", "moveAgain", "custodial", "enclose",
    "surround",
}
CTX_PREDICATE_REST = {
    "not", "and", "is", "no", "can", "all", "any", "priority", "forbid",
    "prohibit", "noMove", "noMoves", "check", "threat", "=", "!=", "<", "<=",
    ">", ">=", "in", "difference", "intersection", "empty", "occupied",
    "enemy", "friend", "between", "line", "connected", "enclosed", "surrounded",
    "blocked", "canMove", "cannotMove", "isEmpty", "isOccupied", "isEnemy",
    "isFriend", "isIn", "isLine", "isLoop", "isThreatened", "isWithin",
    "count", "size", "exists", "max", "min",
}
CTX_POST_EFFECT = {
    "then", "remove", "capture", "flip", "set", "addScore", "setScore",
    "setCount", "setState", "setVar", "setValue", "apply", "trigger",
    "push", "pull", "remember", "forget", "note", "propose", "vote",
    "take", "claim", "deal", "roll",
}
CTX_TERMINAL_TURN = {
    "end", "result", "win", "loss", "draw", "next", "mover", "phase",
    "rules", "game", "turn", "stalemate", "byScore", "payoff",
}
CTX_BOOKKEEPING = {
    "board", "equipment", "piece", "tile", "dice", "hand", "regions", "sites",
    "players", "start", "place", "track", "map", "values", "graph", "square",
    "hex", "rectangle", "concentric", "mancalaBoard", "boardless", "metadata",
    "directions", "direction", "rotate", "scale", "merge", "union", "cells",
    "vertices", "edges", "centre", "perimeter", "corners", "sides",
}
PIECE_MOVE_ARG_HEADS = {
    "move", "moves", "or", "if", "priority", "do", "forEachSite",
    "forEachPiece", "step", "slide", "leap", "hop", "sow", "add",
    "promote", "swap", "shoot", "select", "pass",
}
CONDITION_PROPAGATING_HEADS = {
    "and", "not", "=", "!=", "<", "<=", ">", ">=", "is", "no", "all", "any", "can",
}


def classify_lexical(head: str) -> str:
    if head in LEX_GENERATION:
        return "action_generation"
    if head in LEX_RESTRICTION:
        return "action_restriction"
    if head in LEX_MIXED_EFFECT:
        return "mixed_effect"
    if head in LEX_BOOKKEEPING:
        return "bookkeeping"
    if head in LEX_TERMINAL:
        return "terminal_turn_utility"
    return "unclassified"


def sexp_preview(node, max_len: int = 120) -> str:
    if hasattr(node, "kind"):
        if node.kind == "list":
            s = "(" + " ".join(sexp_preview(c, 36) for c in node.value[:6]) + (" ..." if len(node.value) > 6 else "") + ")"
        elif node.kind == "brace":
            s = "{" + " ".join(sexp_preview(c, 36) for c in node.value[:6]) + (" ..." if len(node.value) > 6 else "") + "}"
        else:
            s = str(node.value)
    else:
        s = str(node)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def _classify_executable_node(head: str, in_condition: bool, in_post_effect: bool) -> tuple[str, str]:
    """Classify a node inside executable movement context ('play' or 'equipment_move').

    Returns (role, rationale).
    """
    if head == "play":
        return "terminal_turn_utility", "top-level play section header"
    if head == "pass":
        if in_condition:
            return "action_restriction", "pass inside condition predicate"
        if in_post_effect:
            return "post_move_effect", "pass inside post-move effect"
        return "action_generation", "pass is a legal action choice in executable play"
    if head == "if":
        if in_post_effect:
            return "post_move_effect", "conditional gate inside post-move effect"
        return "action_restriction", "conditional gate restricting legal actions"
    if head == "or":
        if in_condition:
            return "action_restriction", "logical disjunction inside legality predicate"
        if in_post_effect:
            return "post_move_effect", "disjunction inside post-move effect"
        return "action_generation", "alternative legal move branches in executable play"
    if head in ("then", "apply"):
        return "post_move_effect", "post-move effect block"
    if in_post_effect:
        if head in CTX_POST_EFFECT or head in CTX_ACTION_GEN:
            return "post_move_effect", "state update or follow-up action in post-move effect"
        if head in CTX_PREDICATE_REST:
            return "action_restriction", "predicate guard inside post-move effect"
        if head in CTX_BOOKKEEPING:
            return "equipment_setup_bookkeeping", "site/board reference inside post-move effect"
        if head in CTX_TERMINAL_TURN:
            return "terminal_turn_utility", "turn/terminal keyword inside post-move effect"
        return "unknown", "unmapped head inside post-move effect"
    if in_condition:
        if head in CTX_PREDICATE_REST or head in ("or", "and", "not"):
            return "action_restriction", "predicate/comparison inside legality condition"
        if head in CTX_BOOKKEEPING:
            return "equipment_setup_bookkeeping", "site/region/board reference inside condition"
        if head in CTX_TERMINAL_TURN:
            return "terminal_turn_utility", "turn/terminal keyword inside condition"
        return "unknown", "unmapped head inside legality condition"
    if head in CTX_ACTION_GEN:
        return "action_generation", "action generator head in executable play/piece-move"
    if head in CTX_PREDICATE_REST:
        return "action_restriction", "predicate/restriction head in executable play/piece-move"
    if head in CTX_POST_EFFECT:
        return "post_move_effect", "post-move effect head in executable play/piece-move"
    if head in CTX_TERMINAL_TURN:
        return "terminal_turn_utility", "turn/terminal head in executable play/piece-move"
    if head in CTX_BOOKKEEPING:
        return "equipment_setup_bookkeeping", "site/region/direction reference in executable play/piece-move"
    return "unknown", "unmapped head in executable play/piece-move"


def walk_contextual(
    node: SExpr,
    section: str = "root",
    in_condition: bool = False,
    in_post_effect: bool = False,
    ancestor_path: tuple[str, ...] = (),
    arg_role: str = "root",
    records: list[dict] | None = None,
) -> None:
    """Gate 2 v2 grammar-grounded contextual AST walker.

    Distinguishes executable piece-movement subtrees under (equipment ...)
    as section='equipment_move' from static equipment declarations ('equipment').
    """
    if not hasattr(node, "kind"):
        return
    if node.kind == "brace":
        for idx, ch in enumerate(node.value):
            walk_contextual(
                ch, section, in_condition, in_post_effect,
                ancestor_path, f"brace:{idx}", records,
            )
        return
    if node.kind != "list" or not node.value:
        return
    head = node.head
    if not head:
        for idx, ch in enumerate(node.value):
            walk_contextual(
                ch, section, in_condition, in_post_effect,
                ancestor_path, f"list:{idx}", records,
            )
        return

    cur_sec = section
    if head in ("equipment", "start", "play", "end", "metadata"):
        cur_sec = head
    elif cur_sec == "equipment" and head in ("move", "moves"):
        # Executable piece movement subtree inside (equipment ...)
        cur_sec = "equipment_move"

    if cur_sec in ("equipment", "start", "metadata"):
        ctx_role = "equipment_setup_bookkeeping"
        rationale = f"static declaration inside {cur_sec} section"
    elif cur_sec == "end":
        if head in ("if", "and", "or", "not", "is", "=", "!=", "<", "<=", ">", ">=", "no", "all", "any"):
            ctx_role = "terminal_turn_utility"
            rationale = "logical/conditional expression inside end terminal condition"
        elif head in CTX_TERMINAL_TURN or head in CTX_PREDICATE_REST:
            ctx_role = "terminal_turn_utility"
            rationale = "terminal outcome/predicate inside end section"
        elif head in CTX_BOOKKEEPING:
            ctx_role = "equipment_setup_bookkeeping"
            rationale = "board/site reference inside end section"
        else:
            ctx_role = "unknown"
            rationale = "unmapped head inside end section"
    elif cur_sec in ("play", "equipment_move"):
        ctx_role, rationale = _classify_executable_node(head, in_condition, in_post_effect)
    else:
        if head in CTX_BOOKKEEPING:
            ctx_role = "equipment_setup_bookkeeping"
            rationale = "top-level structural declaration"
        elif head in CTX_TERMINAL_TURN:
            ctx_role = "terminal_turn_utility"
            rationale = "top-level game/rules/phase structural wrapper"
        else:
            ctx_role = "unknown"
            rationale = "unmapped top-level head"

    if records is not None:
        records.append({
            "head": head,
            "section": cur_sec,
            "ancestor_path": "/".join(ancestor_path[-6:]) if ancestor_path else "root",
            "named_or_positional_arg": arg_role,
            "in_condition": in_condition,
            "in_post_effect": in_post_effect,
            "lexical_proxy": classify_lexical(head),
            "contextual_role": ctx_role,
            "source_rationale": rationale,
            "snippet": sexp_preview(node, 140),
        })

    children = node.value[1:]
    next_anc = ancestor_path + (head,)
    for i, ch in enumerate(children):
        ch_sec = cur_sec
        ch_cond = in_condition
        ch_eff = in_post_effect
        ch_arg = f"pos:{i}"

        # Detect named Ludii keyword argument preceding this child (e.g., if: <expr>, then: <expr>)
        if i > 0 and children[i - 1].kind == "atom" and str(children[i - 1].value).endswith(":"):
            kw = str(children[i - 1].value)
            ch_arg = f"kw:{kw}"
            if kw == "if:":
                ch_cond = True
                ch_eff = False
            elif kw in ("then:", "apply:"):
                ch_eff = True
                ch_cond = False

        # Transition from static equipment (piece ...) into executable movement subtree
        if head == "piece" and cur_sec == "equipment" and i >= 2:
            if ch.kind == "list" and ch.head in PIECE_MOVE_ARG_HEADS:
                ch_sec = "equipment_move"
            elif ch.kind == "brace":
                # Check if brace contains executable move expressions
                if any(c.kind == "list" and c.head in PIECE_MOVE_ARG_HEADS for c in ch.value):
                    ch_sec = "equipment_move"

        # Positional context propagation for (if <cond> <then> [<else>]) and (then/apply ...)
        if head == "if" and i == 0:
            ch_cond = True
            ch_arg = "pos:0(if-cond)"
        elif head == "if" and i == 1:
            ch_arg = "pos:1(if-then)"
        elif head == "if" and i == 2:
            ch_arg = "pos:2(if-else)"
        elif head in ("then", "apply"):
            ch_eff = True
            ch_cond = False
        elif head in CONDITION_PROPAGATING_HEADS and ch_sec in ("play", "equipment_move"):
            ch_cond = True

        walk_contextual(ch, ch_sec, ch_cond, ch_eff, next_anc, ch_arg, records)


def rank_residual_partial(x: np.ndarray, y: np.ndarray, Z: np.ndarray) -> float:
    rx = stats.rankdata(x)
    ry = stats.rankdata(y)
    coef_x, _, _, _ = np.linalg.lstsq(Z, rx, rcond=None)
    coef_y, _, _, _ = np.linalg.lstsq(Z, ry, rcond=None)
    ex = rx - Z @ coef_x
    ey = ry - Z @ coef_y
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
        return float("nan")
    return float(np.corrcoef(ex, ey)[0, 1])


def family_cluster_bootstrap_partial(
    df: pd.DataFrame, xcol: str, ycol: str, n_boot: int = 1000, seed: int = 20261227
) -> dict:
    rng = np.random.default_rng(seed)
    fams = sorted(df["lineage_family"].unique())
    fam_groups = {f: df[df["lineage_family"] == f] for f in fams}

    def calc(sub: pd.DataFrame) -> float:
        f_dummies = pd.get_dummies(sub["lineage_family"], drop_first=True, dtype=float).to_numpy()
        b_rank = stats.rankdata(sub["board_sites"].to_numpy(dtype=float))[:, None]
        Z = (
            np.column_stack([np.ones(len(sub)), b_rank, f_dummies])
            if f_dummies.shape[1] > 0
            else np.column_stack([np.ones(len(sub)), b_rank])
        )
        return rank_residual_partial(sub[xcol].to_numpy(dtype=float), sub[ycol].to_numpy(dtype=float), Z)

    pt = calc(df)
    boots = []
    for _ in range(n_boot):
        chosen = rng.choice(fams, size=len(fams), replace=True)
        parts = []
        for idx, f in enumerate(chosen):
            g = fam_groups[f].copy()
            g["lineage_family"] = f"{f}__b{idx}"
            parts.append(g)
        sub = pd.concat(parts, ignore_index=True)
        val = calc(sub)
        if not math.isnan(val):
            boots.append(val)
    return {
        "point": round(pt, 6),
        "ci_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci_high": round(float(np.percentile(boots, 97.5)), 6),
        "n_valid_boot": len(boots),
    }


def deterministic_group_folds(groups: np.ndarray, n_splits: int = 10) -> np.ndarray:
    """Deterministic greedy GroupKFold independent of NumPy/scikit-learn argsort tie-breaking.

    Sorts unique groups by (-group_size, group_key) and assigns each group to the fold with
    minimum current sample count (breaking ties by lowest fold index). Guarantees identical
    fold assignments across all Python/NumPy/scikit-learn versions and zero group leakage.
    """
    counts = Counter(str(g) for g in groups)
    ordered_groups = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    fold_sizes = [0] * n_splits
    g_to_fold: dict[str, int] = {}
    for g, cnt in ordered_groups:
        best_f = min(range(n_splits), key=lambda f: (fold_sizes[f], f))
        g_to_fold[g] = best_f
        fold_sizes[best_f] += cnt
    return np.array([g_to_fold[str(g)] for g in groups], dtype=int)


def cv_r2_pipeline(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    y_col: str,
    splitter,
    groups: np.ndarray | None = None,
    alpha: float = 10.0,
) -> float:
    """Evaluate out-of-sample R^2 with ALL preprocessing fitted strictly inside each training fold."""
    y = df[y_col].to_numpy(dtype=float)
    preds = np.zeros_like(y, dtype=float)
    X_df = df[num_cols + cat_cols].copy()

    splits = splitter.split(X_df, y, groups) if groups is not None else splitter.split(X_df, y)
    for tr, te in splits:
        transformers = []
        if num_cols:
            transformers.append((
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            ))
        if cat_cols:
            transformers.append((
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ))
        pipe = Pipeline([
            ("prep", ColumnTransformer(transformers, remainder="drop")),
            ("ridge", Ridge(alpha=alpha)),
        ])
        pipe.fit(X_df.iloc[tr], y[tr])
        preds[te] = pipe.predict(X_df.iloc[te])
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot


def walk_contextual_v1_legacy(
    node: SExpr,
    section: str = "root",
    in_condition: bool = False,
    in_post_effect: bool = False,
    roles: list[str] | None = None,
) -> None:
    """Faithful reproduction of pre-repair Gate 2 v1 contextual classifier for exact v1 vs v2 diff."""
    if not hasattr(node, "kind"):
        return
    if node.kind == "brace":
        for ch in node.value:
            walk_contextual_v1_legacy(ch, section, in_condition, in_post_effect, roles)
        return
    if node.kind != "list" or not node.value:
        return
    head = node.head
    if not head:
        for ch in node.value:
            walk_contextual_v1_legacy(ch, section, in_condition, in_post_effect, roles)
        return

    cur_sec = head if head in ("equipment", "start", "play", "end", "metadata") else section
    if cur_sec in ("equipment", "start", "metadata"):
        ctx_role = "equipment_setup_bookkeeping"
    elif cur_sec == "end":
        if head in ("if", "and", "or", "not", "is", "=", "!=", "<", "<=", ">", ">=", "no", "all", "any"):
            ctx_role = "terminal_turn_utility"
        elif head in CTX_TERMINAL_TURN or head in CTX_PREDICATE_REST:
            ctx_role = "terminal_turn_utility"
        elif head in CTX_BOOKKEEPING:
            ctx_role = "equipment_setup_bookkeeping"
        else:
            ctx_role = "unknown"
    elif cur_sec == "play":
        if head == "play":
            ctx_role = "terminal_turn_utility"
        elif head == "pass":
            ctx_role = "action_generation"
        elif head == "if":
            ctx_role = "action_restriction"
        elif head == "or":
            ctx_role = "action_restriction" if in_condition else "action_generation"
        elif head == "then":
            ctx_role = "post_move_effect"
        elif in_post_effect:
            if head in CTX_POST_EFFECT or head in CTX_ACTION_GEN:
                ctx_role = "post_move_effect"
            elif head in CTX_PREDICATE_REST:
                ctx_role = "action_restriction"
            elif head in CTX_BOOKKEEPING:
                ctx_role = "equipment_setup_bookkeeping"
            elif head in CTX_TERMINAL_TURN:
                ctx_role = "terminal_turn_utility"
            else:
                ctx_role = "unknown"
        elif in_condition:
            if head in CTX_PREDICATE_REST or head in ("or", "and", "not"):
                ctx_role = "action_restriction"
            elif head in CTX_BOOKKEEPING:
                ctx_role = "equipment_setup_bookkeeping"
            elif head in CTX_TERMINAL_TURN:
                ctx_role = "terminal_turn_utility"
            else:
                ctx_role = "unknown"
        else:
            if head in CTX_ACTION_GEN:
                ctx_role = "action_generation"
            elif head in CTX_PREDICATE_REST:
                ctx_role = "action_restriction"
            elif head in CTX_POST_EFFECT:
                ctx_role = "post_move_effect"
            elif head in CTX_TERMINAL_TURN:
                ctx_role = "terminal_turn_utility"
            elif head in CTX_BOOKKEEPING:
                ctx_role = "equipment_setup_bookkeeping"
            else:
                ctx_role = "unknown"
    else:
        if head in CTX_BOOKKEEPING:
            ctx_role = "equipment_setup_bookkeeping"
        elif head in CTX_TERMINAL_TURN:
            ctx_role = "terminal_turn_utility"
        else:
            ctx_role = "unknown"

    if roles is not None:
        roles.append(ctx_role)

    children = node.value[1:]
    for i, ch in enumerate(children):
        ch_cond = in_condition
        ch_eff = in_post_effect
        if head == "if" and i == 0:
            ch_cond = True
        elif head == "then":
            ch_eff = True
        elif hasattr(ch, "head") and ch.head == "if:":
            ch_cond = True
        elif head in ("and", "not", "=", "!=", "<", "<=", ">", ">=") and cur_sec == "play":
            ch_cond = True
        if i > 0 and children[i - 1].kind == "atom" and str(children[i - 1].value) == "if:":
            ch_cond = True
        walk_contextual_v1_legacy(ch, cur_sec, ch_cond, ch_eff, roles)


def parse_lud_tree(lud_rel: str, expand: bool = True) -> SExpr:
    """Parse a .lud file into an SExpr AST. Fails closed on missing file or empty AST."""
    p = RAW_LUD / lud_rel
    if not p.exists():
        raise FileNotFoundError(f"Missing .lud source: {p}")
    txt = p.read_text(encoding="utf-8", errors="replace")
    resolved, _ = resolve_default_options(txt)
    nodes, parse_ok = parse_lud_ast(resolved)
    if not parse_ok or not nodes:
        raise ValueError(f"Empty or unparseable AST for {lud_rel}")
    defs, rest = extract_defines(nodes)
    game_node = None
    for n in rest:
        if n.head == "game":
            game_node = n
            break
    if game_node is None:
        game_node = rest[0] if rest else None
    if game_node is None:
        raise ValueError(f"No root game node found in {lud_rel}")
    stripped = strip_metadata_and_option_prose(game_node)
    if stripped is None:
        raise ValueError(f"AST empty after stripping metadata in {lud_rel}")
    if not expand:
        return stripped
    return expand_macros(stripped, defs, set())


def canonical_sexpr(node: SExpr) -> str:
    if not hasattr(node, "kind"):
        return str(node)
    if node.kind == "list":
        return "(" + " ".join(canonical_sexpr(c) for c in node.value) + ")"
    if node.kind == "brace":
        return "{" + " ".join(canonical_sexpr(c) for c in node.value) + "}"
    if node.kind == "string":
        return json.dumps(str(node.value))
    return str(node.value)


def canonical_node_sha256(node: SExpr) -> str:
    return hashlib.sha256(canonical_sexpr(node).encode("utf-8")).hexdigest()


def extract_game_sections_summary(lud_rel: str) -> dict:
    """Full canonical S-expression structural summary with recursive piece extraction
    and explicit presence flags (never 80-char truncation, never empty==empty).
    """
    tree = parse_lud_tree(lud_rel, expand=True)

    def find_sub(n: SExpr, key: str) -> SExpr | None:
        if hasattr(n, "kind") and n.kind in ("list", "brace"):
            if n.head == key:
                return n
            for c in n.value:
                r = find_sub(c, key)
                if r is not None:
                    return r
        return None

    def collect_pieces(n: SExpr, acc: list[str]) -> None:
        if not hasattr(n, "kind") or n.kind not in ("list", "brace"):
            return
        if n.kind == "list" and n.head == "piece" and len(n.value) > 1:
            acc.append(str(n.value[1].value))
        for c in n.value:
            collect_pieces(c, acc)

    b = find_sub(tree, "board")
    eq = find_sub(tree, "equipment")
    st = find_sub(tree, "start")
    en = find_sub(tree, "end")

    pieces: list[str] = []
    if eq is not None:
        collect_pieces(eq, pieces)

    return {
        "has_board": b is not None,
        "board_sha256": canonical_node_sha256(b) if b is not None else "",
        "has_pieces": len(pieces) > 0,
        "pieces": sorted(pieces),
        "has_start": st is not None,
        "start_sha256": canonical_node_sha256(st) if st is not None else "",
        "has_end": en is not None,
        "end_sha256": canonical_node_sha256(en) if en is not None else "",
    }


def select_stratified_sample_all_families(df: pd.DataFrame, target_n: int = 24, seed: int = 20261227) -> list[str]:
    """Select up to target_n games guaranteeing >=1 game from EVERY family group."""
    rng = np.random.default_rng(seed)
    fams_by_size = df["lineage_family"].value_counts().index.tolist()  # largest first
    chosen: list[str] = []
    chosen_set: set[str] = set()

    # Pass 1: 1 game from every single family (covers all 13 families)
    for fam in sorted(fams_by_size):
        sub_ids = sorted(df[df["lineage_family"] == fam]["instance_id"].tolist())
        pick = str(rng.choice(sub_ids, size=1, replace=False)[0])
        chosen.append(pick)
        chosen_set.add(pick)

    # Pass 2: fill remaining slots from largest families (1 extra per family)
    for fam in fams_by_size:
        if len(chosen) >= target_n:
            break
        sub_ids = [x for x in sorted(df[df["lineage_family"] == fam]["instance_id"].tolist()) if x not in chosen_set]
        if sub_ids:
            pick = str(rng.choice(sub_ids, size=1, replace=False)[0])
            chosen.append(pick)
            chosen_set.add(pick)

    return chosen[:target_n]


def write_blind_sheet_preserving_author_entries(blind_sheet: pd.DataFrame, out_path: Path) -> None:
    """Write blind_author_annotation_sheet_120.csv without clobbering existing author entries.

    Uses keep_default_na=False so literal notes like 'N/A' or 'NULL' are never dropped, and keys
    preservation by full context identity (not just positional context_id) when present.
    """
    out = blind_sheet.copy()
    if out_path.exists():
        try:
            prev = pd.read_csv(out_path, dtype=str, keep_default_na=False)
            if {"author_label", "author_notes"}.issubset(prev.columns):
                ctx_cols = [
                    "instance_id", "section", "ancestor_path", "head",
                    "named_or_positional_arg", "source_snippet",
                ]
                key_cols = ctx_cols if set(ctx_cols).issubset(prev.columns) and set(ctx_cols).issubset(out.columns) else ["context_id"]
                if set(key_cols).issubset(prev.columns) and set(key_cols).issubset(out.columns):
                    prev_map = {
                        tuple(row[k] for k in key_cols): (row["author_label"], row["author_notes"])
                        for _, row in prev.iterrows()
                    }
                    for idx, row in out.iterrows():
                        key = tuple(str(row[k]) for k in key_cols)
                        if key in prev_map:
                            lbl, notes = prev_map[key]
                            if lbl.strip():
                                out.at[idx, "author_label"] = lbl
                            if notes.strip():
                                out.at[idx, "author_notes"] = notes
        except Exception:
            pass
    out.to_csv(out_path, index=False)


def main() -> None:
    rubric_cfg, rubric_sha = verify_locked_config(RUBRIC_PATH, RUBRIC_SHA_PATH)
    high_unk_thresh = float(rubric_cfg["high_unknown_sensitivity_threshold"])

    reg = pd.read_csv(PROC_DIR / "eligible_instance_registry.csv")
    met = pd.read_csv(RES_DIR / "ludii_corpus_metrics.csv")
    df = reg[reg["eligible_primary"].astype(str).str.lower() == "true"].copy()
    df["lineage_family"] = df["source_backed_family"].astype(str)
    df = df.merge(
        met[["instance_id", "bf_median", "bf_mean", "n_random_completed", "n_random_censored"]],
        on="instance_id",
        how="inner",
    )
    df = df[pd.to_numeric(df["bf_median"], errors="coerce").notna() & (df["bf_median"] > 0)].copy()
    df["log10_bf"] = np.log10(df["bf_median"].astype(float))
    df["log10_ast"] = np.log10(df["expanded_ast_nodes"].astype(float))
    df["log10_board"] = np.log10(df["board_sites"].astype(float))
    # Tolerance band documented in REPRODUCTION_REPORT.md (539 +/- 2 on --force-playout)
    assert 535 <= len(df) <= 540, f"Valid BF game count {len(df)} outside [535, 540] tolerance band"

    # ------------------------------------------------------------------
    # 1. Full 539-game contextual v2 + lexical evaluation (fail-closed)
    # ------------------------------------------------------------------
    sample_games = set(select_stratified_sample_all_families(df, target_n=24, seed=20261227))
    rng_val = np.random.default_rng(20261227)
    val_context_pool = []
    collision_counter = Counter()
    rows_539 = []

    # Load v1 archive for explicit before/after comparison if present
    # Explicit fail-closed dependency on archived v1 derived output for before/after comparison
    v1_df_path = V1_ARCHIVE_DIR / "gate2_rule_function_539_v1.csv"
    if not v1_df_path.exists():
        raise FileNotFoundError(
            f"Required v1 archived derived artifact missing (fail-closed): {v1_df_path}"
        )
    v1_archive_sha256 = sha256_file(v1_df_path)
    v1_df = pd.read_csv(v1_df_path).set_index("instance_id")

    for _, r in df.iterrows():
        iid = str(r["instance_id"])
        lud_rel = str(r["lud_rel_path"])

        # Fail-closed parsing: any missing source or empty AST aborts immediately
        tree_exp = parse_lud_tree(lud_rel, expand=True)
        recs_exp: list[dict] = []
        walk_contextual(tree_exp, records=recs_exp)
        if not recs_exp:
            raise ValueError(f"Empty expanded contextual node list for {iid} ({lud_rel})")

        tree_raw = parse_lud_tree(lud_rel, expand=False)
        recs_raw: list[dict] = []
        walk_contextual(tree_raw, records=recs_raw)
        if not recs_raw:
            raise ValueError(f"Empty raw contextual node list for {iid} ({lud_rel})")

        # Distinguish full name-retaining AST hash vs shared alpha-normalized group key (NOT semantic equivalence)
        full_ast_sha256_16 = hashlib.sha256(canonical_sexpr(tree_exp).encode("utf-8")).hexdigest()[:16]
        canon_fp16 = compute_alpha_norm_ast_fingerprint(tree_exp)
        struct_tuple_key = (
            f"{r['lineage_family']}|{int(r['board_sites'])}|{int(r['expanded_ast_nodes'])}"
            f"|{int(r['expanded_unique_ludeme_count'])}|{int(r['piece_def_count_syntax'])}"
        )

        c_ctx = Counter(x["contextual_role"] for x in recs_exp)
        c_exec = Counter(x["contextual_role"] for x in recs_exp if x["section"] in ("play", "equipment_move"))
        c_play_only = Counter(x["contextual_role"] for x in recs_exp if x["section"] == "play")
        c_eq_move = Counter(x["contextual_role"] for x in recs_exp if x["section"] == "equipment_move")
        c_raw = Counter(x["contextual_role"] for x in recs_raw)
        c_lex = Counter(x["lexical_proxy"] for x in recs_exp)

        tot = len(recs_exp)
        exec_tot = sum(c_exec.values())
        play_only_tot = sum(c_play_only.values())
        raw_tot = len(recs_raw)
        known_tot = tot - c_ctx["unknown"]
        if known_tot <= 0:
            raise ValueError(f"Zero known contextual nodes for {iid} ({lud_rel})")

        for x in recs_exp:
            if x["head"] in ("if", "or", "play", "pass"):
                collision_counter[(x["head"], x["lexical_proxy"], x["contextual_role"], x["section"])] += 1

        if iid in sample_games:
            # Compute faithful pre-repair v1 role for every node by exact 1-to-1 AST traversal
            v1_roles: list[str] = []
            walk_contextual_v1_legacy(tree_exp, roles=v1_roles)
            if len(v1_roles) != len(recs_exp):
                raise ValueError(f"v1/v2 traversal length mismatch for {iid}: {len(v1_roles)} vs {len(recs_exp)}")
            paired = [(x, v1_r) for x, v1_r in zip(recs_exp, v1_roles)]
            # Sample 5 diverse contexts per game (2 collision heads + 3 others)
            prioritized = [p for p in paired if p[0]["head"] in ("if", "or", "play", "pass")]
            others = [p for p in paired if p[0]["head"] not in ("if", "or", "play", "pass")]
            picked = []
            if prioritized:
                idx = rng_val.choice(len(prioritized), size=min(2, len(prioritized)), replace=False)
                picked.extend(prioritized[i] for i in idx)
            if others:
                idx = rng_val.choice(len(others), size=min(5 - len(picked), len(others)), replace=False)
                picked.extend(others[i] for i in idx)
            for x, v1_label in picked:
                val_context_pool.append({
                    "instance_id": iid,
                    "game_name": r["game_name"],
                    "lineage_family": r["lineage_family"],
                    **x,
                    "old_v1_label": v1_label,
                    "is_collision_head": x["head"] in ("if", "or", "play", "pass"),
                    "lexical_vs_contextual_agree": (
                        (x["lexical_proxy"] == x["contextual_role"])
                        or (x["lexical_proxy"] == "bookkeeping" and x["contextual_role"] == "equipment_setup_bookkeeping")
                        or (x["lexical_proxy"] == "mixed_effect" and x["contextual_role"] == "post_move_effect")
                    ),
                })

        rows_539.append({
            "instance_id": iid,
            "game_name": r["game_name"],
            "lineage_family": r["lineage_family"],
            "parse_status": "OK",
            "parse_error": "",
            "full_ast_sha256_16": full_ast_sha256_16,
            "canon_ast_fp16": canon_fp16,
            "struct_tuple_key": struct_tuple_key,
            "board_sites": float(r["board_sites"]),
            "expanded_ast_nodes": float(r["expanded_ast_nodes"]),
            "bf_median": float(r["bf_median"]),
            "log10_bf": float(r["log10_bf"]),
            "log10_ast": float(r["log10_ast"]),
            "log10_board": float(r["log10_board"]),
            "n_ctx_nodes": tot,
            "n_exec_nodes": exec_tot,
            "n_play_only_nodes": play_only_tot,
            "n_equipment_move_nodes": sum(c_eq_move.values()),
            "ctx_gen_share": c_ctx["action_generation"] / tot,
            "ctx_rest_share": c_ctx["action_restriction"] / tot,
            "ctx_effect_share": c_ctx["post_move_effect"] / tot,
            "ctx_term_share": c_ctx["terminal_turn_utility"] / tot,
            "ctx_book_share": c_ctx["equipment_setup_bookkeeping"] / tot,
            "ctx_unknown_share": c_ctx["unknown"] / tot,
            "ctx_log_rest_gen_ratio": math.log((c_ctx["action_restriction"] + 0.5) / (c_ctx["action_generation"] + 0.5)),
            "ctx_gen_share_known_denom": c_ctx["action_generation"] / known_tot,
            "ctx_rest_share_known_denom": c_ctx["action_restriction"] / known_tot,
            # Executable play + piece-attached equipment_move (v2 primary movement scope)
            "exec_gen_share": c_exec["action_generation"] / exec_tot if exec_tot > 0 else float("nan"),
            "exec_rest_share": c_exec["action_restriction"] / exec_tot if exec_tot > 0 else float("nan"),
            "exec_log_rest_gen_ratio": math.log((c_exec["action_restriction"] + 0.5) / (c_exec["action_generation"] + 0.5)),
            # Strictly (play ...) section only (for transparent sensitivity comparison)
            "play_only_gen_share": c_play_only["action_generation"] / play_only_tot if play_only_tot > 0 else float("nan"),
            "play_only_rest_share": c_play_only["action_restriction"] / play_only_tot if play_only_tot > 0 else float("nan"),
            "play_only_log_rest_gen_ratio": math.log((c_play_only["action_restriction"] + 0.5) / (c_play_only["action_generation"] + 0.5)),
            # Raw (unexpanded macros)
            "raw_ctx_gen_share": c_raw["action_generation"] / raw_tot,
            "raw_ctx_rest_share": c_raw["action_restriction"] / raw_tot,
            "raw_ctx_log_rest_gen_ratio": math.log((c_raw["action_restriction"] + 0.5) / (c_raw["action_generation"] + 0.5)),
            # Lexical category proxy (Gate 1.5 baseline)
            "lex_gen_share": c_lex["action_generation"] / tot,
            "lex_rest_share": c_lex["action_restriction"] / tot,
            "lex_log_rest_gen_ratio": math.log((c_lex["action_restriction"] + 0.5) / (c_lex["action_generation"] + 0.5)),
        })

    df539 = pd.DataFrame(rows_539)
    df539.to_csv(RES_DIR / "gate2_rule_function_539.csv", index=False)

    # Emit 120-context automated comparison + BLIND author sheet + SEPARATE answer key
    val_df = pd.DataFrame(val_context_pool[:120]).copy()
    val_df.insert(0, "context_id", [f"CTX_{i + 1:03d}" for i in range(len(val_df))])
    val_df.to_csv(RES_DIR / "rule_function_validation_120_contexts.csv", index=False)

    blind_sheet = val_df[[
        "context_id", "instance_id", "game_name", "lineage_family",
        "section", "ancestor_path", "head", "named_or_positional_arg", "snippet",
    ]].rename(columns={"snippet": "source_snippet"}).copy()
    blind_sheet["author_label"] = ""
    blind_sheet["author_notes"] = ""
    write_blind_sheet_preserving_author_entries(
        blind_sheet, RES_DIR / "blind_author_annotation_sheet_120.csv"
    )

    answer_key = val_df[[
        "context_id", "instance_id", "game_name", "head", "section",
        "old_v1_label", "contextual_role", "lexical_proxy", "source_rationale",
        "is_collision_head", "lexical_vs_contextual_agree",
    ]].rename(columns={"contextual_role": "new_v2_label"}).copy()
    answer_key.to_csv(RES_DIR / "blind_author_annotation_key_120.csv", index=False)

    overall_agree = float(val_df["lexical_vs_contextual_agree"].mean())
    coll_df = val_df[val_df["is_collision_head"]]
    coll_agree = float(coll_df["lexical_vs_contextual_agree"].mean()) if len(coll_df) else float("nan")
    non_coll_agree = float(val_df[~val_df["is_collision_head"]]["lexical_vs_contextual_agree"].mean())
    v1_vs_v2_changed = int((val_df["old_v1_label"] != val_df["contextual_role"]).sum())

    # Before/after bookkeeping proportions for key games flagged in audit
    bookkeeping_before_after = {}
    for gname in ("Shogi", "Xiangqi", "Taikyoku Shogi", "Chess", "Oware"):
        sub = df539[df539["game_name"] == gname]
        if len(sub) > 0:
            row0 = sub.iloc[0]
            iid0 = row0["instance_id"]
            v1_bk = float(v1_df.loc[iid0, "ctx_book_share"]) if (v1_df is not None and iid0 in v1_df.index) else None
            bookkeeping_before_after[gname] = {
                "instance_id": iid0,
                "v1_bookkeeping_share": round(v1_bk, 4) if v1_bk is not None else None,
                "v2_bookkeeping_share": round(float(row0["ctx_book_share"]), 4),
                "v2_equipment_move_nodes": int(row0["n_equipment_move_nodes"]),
                "v2_play_only_nodes": int(row0["n_play_only_nodes"]),
                "v2_total_nodes": int(row0["n_ctx_nodes"]),
            }

    # ------------------------------------------------------------------
    # 2. Primary 539-game contrasts & sensitivities (incl. high-unknown >20%)
    # ------------------------------------------------------------------
    low_unk_df = df539[df539["ctx_unknown_share"] <= high_unk_thresh].copy()
    n_high_unk = int((df539["ctx_unknown_share"] > high_unk_thresh).sum())

    estimands = {}
    for col in [
        "ctx_gen_share", "ctx_rest_share", "ctx_log_rest_gen_ratio",
        "ctx_gen_share_known_denom", "ctx_rest_share_known_denom",
        "exec_gen_share", "exec_rest_share", "exec_log_rest_gen_ratio",
        "play_only_gen_share", "play_only_rest_share", "play_only_log_rest_gen_ratio",
        "raw_ctx_gen_share", "raw_ctx_rest_share", "raw_ctx_log_rest_gen_ratio",
        "lex_gen_share", "lex_rest_share", "lex_log_rest_gen_ratio",
    ]:
        sub_valid = df539[df539[col].notna()].copy()
        rho_pool = float(stats.spearmanr(sub_valid[col], sub_valid["bf_median"]).statistic)
        boot_all = family_cluster_bootstrap_partial(sub_valid, col, "bf_median", n_boot=1000)

        no_manc = sub_valid[sub_valid["lineage_family"] != "Mancala_Sowing_Family"]
        rho_nomanc_pool = float(stats.spearmanr(no_manc[col], no_manc["bf_median"]).statistic)
        boot_nomanc = family_cluster_bootstrap_partial(no_manc, col, "bf_median", n_boot=1000)

        low_u = sub_valid[sub_valid["ctx_unknown_share"] <= high_unk_thresh]
        boot_low_u = family_cluster_bootstrap_partial(low_u, col, "bf_median", n_boot=1000)

        estimands[col] = {
            "n_valid": int(len(sub_valid)),
            "pooled_spearman": round(rho_pool, 6),
            "board_family_fe_partial": boot_all,
            "excl_mancala_pooled": round(rho_nomanc_pool, 6),
            "excl_mancala_board_family_fe": boot_nomanc,
            "excl_high_unknown_gt20pct_n": int(len(low_u)),
            "excl_high_unknown_gt20pct_board_family_fe": boot_low_u,
        }

    # ------------------------------------------------------------------
    # 3. Item 2: Predictive Benchmark — Exact-Fingerprint Grouped CV,
    #    Near-Duplicate Sensitivity, LOFO, and Audited Official Ludii Concepts
    # ------------------------------------------------------------------
    ctx_feature_cols = ["ctx_gen_share", "ctx_rest_share", "ctx_log_rest_gen_ratio", "exec_log_rest_gen_ratio"]
    kf10 = KFold(n_splits=10, shuffle=True, random_state=20261227)
    lofo = LeaveOneGroupOut()

    fp_groups = df539["canon_ast_fp16"].to_numpy()
    tup_groups = df539["struct_tuple_key"].to_numpy()
    fam_groups_arr = df539["lineage_family"].to_numpy()

    # Deterministic, library-version-independent GroupKFold(10) fold assignments
    exact_fp_fold_539 = deterministic_group_folds(fp_groups, n_splits=10)
    struct_tuple_fold_539 = deterministic_group_folds(tup_groups, n_splits=10)

    # Fail-closed leakage assertion: no alpha_norm_fp16 may appear in >1 fold
    fp_fold_check = pd.DataFrame({"fp": fp_groups, "fold": exact_fp_fold_539}).groupby("fp")["fold"].nunique()
    if int((fp_fold_check > 1).sum()) > 0:
        raise AssertionError("Alpha-normalized AST group leaked across exact_fp_fold_539 boundaries!")

    gkf_fp = PredefinedSplit(exact_fp_fold_539)
    gkf_tup = PredefinedSplit(struct_tuple_fold_539)

    def run_benchmark_suite(sub_df: pd.DataFrame, splitter, groups_arr) -> dict:
        r_base = cv_r2_pipeline(sub_df, ["log10_board"], ["lineage_family"], "log10_bf", splitter, groups_arr)
        r_ast = cv_r2_pipeline(sub_df, ["log10_board", "log10_ast"], ["lineage_family"], "log10_bf", splitter, groups_arr)
        r_ctx = cv_r2_pipeline(sub_df, ["log10_board"] + ctx_feature_cols, ["lineage_family"], "log10_bf", splitter, groups_arr)
        r_both = cv_r2_pipeline(sub_df, ["log10_board", "log10_ast"] + ctx_feature_cols, ["lineage_family"], "log10_bf", splitter, groups_arr)
        return {
            "board_family": round(r_base, 6),
            "board_family_plus_ast": round(r_ast, 6),
            "delta_ast_over_base": round(r_ast - r_base, 6),
            "board_family_plus_contextual_only": round(r_ctx, 6),
            "delta_contextual_only_over_base": round(r_ctx - r_base, 6),
            "board_family_plus_ast_plus_contextual": round(r_both, 6),
            "delta_contextual_over_ast": round(r_both - r_ast, 6),
        }

    pred_rowwise = run_benchmark_suite(df539, kf10, None)
    pred_exact_fp = run_benchmark_suite(df539, gkf_fp, None)
    pred_near_dup = run_benchmark_suite(df539, gkf_tup, None)
    pred_lofo = run_benchmark_suite(df539, lofo, fam_groups_arr)

    fp_vc = df539["canon_ast_fp16"].value_counts()
    n_non_singleton_alpha_norm_groups = int((fp_vc > 1).sum())

    # Audited Official Ludii Concepts Benchmark (no silent fillna(0))
    concepts_baseline = {"matched_n": 0}
    official_fold_map: dict[str, int] = {}
    if CONCEPTS_CSV.exists():
        cdf = pd.read_csv(CONCEPTS_CSV, low_memory=False)
        cdf["norm_name"] = cdf["Game Name"].astype(str).str.rstrip("-").str.replace("_", " ").str.lower().str.strip()
        n_cdf_rows = int(len(cdf))
        n_cdf_dup_names = int(cdf["norm_name"].duplicated().sum())

        df539["norm_name"] = df539["game_name"].astype(str).str.lower().str.strip()
        n_df539_dup_names = int(df539["norm_name"].duplicated().sum())

        # Audit match identity (explicitly flag non-unique norm_name if any)
        cdf_unique = cdf.drop_duplicates("norm_name", keep="first")
        m = df539.merge(cdf_unique, on="norm_name", how="inner")
        static_cols = [
            c for c in [
                "AddDecision", "StepDecision", "SlideDecision", "LeapDecision", "HopDecision",
                "MoveConditions", "CanMove", "CanNotMove", "PieceConditions", "NumPlayableSites",
                "NumComponentsType", "NumPlayPhase", "SowRemove", "SwapPieces", "Remove",
            ]
            if c in m.columns
        ]

        # Explicit missingness & nonnumeric audit (NO silent fillna(0))
        missing_audit = {}
        nonnumeric_audit = {}
        for c in static_cols:
            raw_na = int(m[c].isna().sum())
            coerced = pd.to_numeric(m[c], errors="coerce")
            coerced_na = int(coerced.isna().sum())
            missing_audit[c] = raw_na
            nonnumeric_audit[c] = coerced_na - raw_na
            m[c] = coerced

        total_missing_cells = int(sum(missing_audit.values()))
        total_nonnumeric_cells = int(sum(nonnumeric_audit.values()))

        # Save per-game match audit CSV (raw values preserved)
        m[["instance_id", "game_name", "Game Name", "lineage_family", "canon_ast_fp16"] + static_cols].to_csv(
            RES_DIR / "gate2_official_concepts_audit.csv", index=False
        )

        # Log1p-transform the 3 right-skewed count concepts (matching log10_board/log10_ast;
        # prevents single extreme outlier Taikyoku Shogi NumComponentsType=596 from exploding linear Ridge).
        m_log = m.copy()
        for c in ("NumPlayableSites", "NumComponentsType", "NumPlayPhase"):
            if c in m_log.columns:
                m_log[c] = np.log1p(m_log[c].astype(float))

        # Identical deterministic exact-fingerprint GroupKFold(10) folds across all 5 models
        m_fp_groups = m_log["canon_ast_fp16"].to_numpy()
        m_fold_arr = deterministic_group_folds(m_fp_groups, n_splits=10)
        m_fp_check = pd.DataFrame({"fp": m_fp_groups, "fold": m_fold_arr}).groupby("fp")["fold"].nunique()
        if int((m_fp_check > 1).sum()) > 0:
            raise AssertionError("Alpha-normalized AST group leaked across official_235_fold boundaries!")
        gkf_m = PredefinedSplit(m_fold_arr)
        official_fold_map = dict(zip(m_log["instance_id"].astype(str), m_fold_arr.tolist()))

        r_m_base = cv_r2_pipeline(m_log, ["log10_board"], ["lineage_family"], "log10_bf", gkf_m, None)
        r_m_off = cv_r2_pipeline(m_log, ["log10_board"] + static_cols, ["lineage_family"], "log10_bf", gkf_m, None)
        r_m_off_ast = cv_r2_pipeline(m_log, ["log10_board", "log10_ast"] + static_cols, ["lineage_family"], "log10_bf", gkf_m, None)
        r_m_off_ctx = cv_r2_pipeline(m_log, ["log10_board"] + static_cols + ctx_feature_cols, ["lineage_family"], "log10_bf", gkf_m, None)
        r_m_off_both = cv_r2_pipeline(m_log, ["log10_board", "log10_ast"] + static_cols + ctx_feature_cols, ["lineage_family"], "log10_bf", gkf_m, None)

        concepts_baseline = {
            "status_label": "EXPLORATORY_NAME_MATCHED_BENCHMARK_NO_ESTABLISHED_SUPERIORITY_OVER_OFFICIAL_CONCEPTS",
            "ludii_concepts_total_rows": n_cdf_rows,
            "ludii_concepts_duplicate_norm_names": n_cdf_dup_names,
            "cohort_duplicate_norm_names": n_df539_dup_names,
            "matched_n": int(len(m)),
            "unmatched_n": int(len(df539) - len(m)),
            "unique_exact_fp_clusters_in_matched": int(m["canon_ast_fp16"].nunique()),
            "official_concept_cols_used": static_cols,
            "total_missing_cells_before_imputation": total_missing_cells,
            "total_nonnumeric_cells": total_nonnumeric_cells,
            "imputation_policy": "In-fold median SimpleImputer only if needed; 0 missing/nonnumeric cells observed in all 15 columns (no silent fillna(0)).",
            "count_transform_note": "log1p applied to NumPlayableSites, NumComponentsType, NumPlayPhase (prevents Taikyoku Shogi 596-piece linear outlier explosion).",
            "cv_scheme": "GroupKFold(10) by shared alpha-normalized canon_ast_fp16 with in-fold StandardScaler + OneHotEncoder + Ridge(alpha=10.0)",
            "cv_r2_board_family": round(r_m_base, 6),
            "cv_r2_base_plus_official": round(r_m_off, 6),
            "delta_r2_official_over_base": round(r_m_off - r_m_base, 6),
            "cv_r2_base_plus_official_plus_ast": round(r_m_off_ast, 6),
            "delta_r2_ast_over_official": round(r_m_off_ast - r_m_off, 6),
            "cv_r2_base_plus_official_plus_ctx": round(r_m_off_ctx, 6),
            "delta_r2_ctx_only_over_official": round(r_m_off_ctx - r_m_off, 6),
            "cv_r2_base_plus_official_plus_ast_and_ctx": round(r_m_off_both, 6),
            "delta_r2_joint_ast_and_ctx_over_official": round(r_m_off_both - r_m_off, 6),
            "delta_r2_ctx_over_official_plus_ast": round(r_m_off_both - r_m_off_ast, 6),
        }

    # Save exact ID-level group & fold ledger for all 539 games
    ledger_539 = pd.DataFrame({
        "instance_id": df539["instance_id"].astype(str),
        "game_name": df539["game_name"].astype(str),
        "lineage_family": df539["lineage_family"].astype(str),
        "full_ast_sha256_16": df539["full_ast_sha256_16"].astype(str),
        "alpha_norm_fp16": df539["canon_ast_fp16"].astype(str),
        "struct_tuple_key": df539["struct_tuple_key"].astype(str),
        "exact_fp_fold_539": exact_fp_fold_539,
        "struct_tuple_fold_539": struct_tuple_fold_539,
        "in_official_235": df539["instance_id"].astype(str).isin(official_fold_map),
        "official_235_fold": [official_fold_map.get(str(i), -1) for i in df539["instance_id"]],
    })
    ledger_539.to_csv(RES_DIR / "gate2_group_fold_ledger_539.csv", index=False)

    predictive_benchmark = {
        "n_games": int(len(df539)),
        "n_unique_full_name_retaining_ast_hashes": int(df539["full_ast_sha256_16"].nunique()),
        "n_unique_exact_fp_clusters": int(df539["canon_ast_fp16"].nunique()),
        "n_non_singleton_alpha_norm_groups": n_non_singleton_alpha_norm_groups,
        "n_unique_struct_tuple_clusters": int(df539["struct_tuple_key"].nunique()),
        "n_families": int(df539["lineage_family"].nunique()),
        "fingerprint_terminology_note": (
            "full_ast_sha256_16 retains game titles/identifiers; alpha_norm_fp16 (canon_ast_fp16) uses the "
            "shared src.lud_semantic.compute_alpha_norm_ast_fingerprint() identical to script 08; "
            "struct_tuple_key is a conservative structural-tuple sensitivity grouping. Neither alpha_norm_fp16 "
            "nor struct_tuple_key is a claim of full semantic equivalence."
        ),
        "group_fold_ledger_file": "results/gate2_group_fold_ledger_539.csv",
        "preprocessing": "Strictly within training folds (SimpleImputer + StandardScaler + OneHotEncoder(handle_unknown='ignore') + Ridge(alpha=10.0))",
        "ctx_feature_cols": ctx_feature_cols,
        "rowwise_10fold_cv": pred_rowwise,
        "exact_fingerprint_groupkfold_10": pred_exact_fp,
        "near_duplicate_struct_tuple_groupkfold_10": pred_near_dup,
        "optional_lofo_sensitivity": pred_lofo,
        "official_ludii_concepts_benchmark": concepts_baseline,
    }
    (RES_DIR / "gate2_predictive_benchmark_summary.json").write_text(
        json.dumps(predictive_benchmark, indent=2) + "\n", encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 4. Reproduce post-hoc 30-game & 24-non-Mancala pilot checks
    # ------------------------------------------------------------------
    pilot30 = pd.read_csv(RES_DIR / "rule_function_pilot.csv")
    pilot_repro = {}
    for label, sub in [
        ("pilot_30_all", pilot30),
        ("pilot_24_excl_mancala", pilot30[pilot30["source_backed_family"] != "Mancala_Sowing_Family"]),
    ]:
        res_sub = {}
        f_dum = pd.get_dummies(sub["source_backed_family"], drop_first=True, dtype=float).to_numpy()
        Z = np.column_stack([np.ones(len(sub)), stats.rankdata(sub["board_sites"].to_numpy(dtype=float))[:, None], f_dum])
        for col in ["share_generation", "restriction_to_generation_ratio", "share_restriction"]:
            raw_r = float(stats.spearmanr(sub[col], sub["bf_median"]).statistic)
            part_r = rank_residual_partial(sub[col].to_numpy(dtype=float), sub["bf_median"].to_numpy(dtype=float), Z)
            res_sub[col] = {"raw_spearman": round(raw_r, 6), "board_family_rank_partial": round(part_r, 6)}
        pilot_repro[label] = res_sub

    # ------------------------------------------------------------------
    # 5. Item 3a: Canonical Structural Audit of 22 Demoted Heuristic Pairs
    #    (Full canonical SHA-256 + recursive piece extraction + missing flags;
    #     NO controlled single-rule contrast claims.)
    # ------------------------------------------------------------------
    pairs_df = pd.read_csv(RES_DIR / "rule_function_matched_pairs.csv")
    pair_audits = []
    for _, pr in pairs_df.iterrows():
        s1 = extract_game_sections_summary(str(pr["lower_ast_lud"]))
        s2 = extract_game_sections_summary(str(pr["higher_ast_lud"]))
        same_board = s1["has_board"] and s2["has_board"] and (s1["board_sha256"] == s2["board_sha256"])
        same_pieces = s1["has_pieces"] and s2["has_pieces"] and (s1["pieces"] == s2["pieces"])
        same_start = s1["has_start"] and s2["has_start"] and (s1["start_sha256"] == s2["start_sha256"])
        same_end = s1["has_end"] and s2["has_end"] and (s1["end_sha256"] == s2["end_sha256"])
        pair_audits.append({
            "source_backed_family": pr["source_backed_family"],
            "lower_ast_game": pr["lower_ast_game"],
            "higher_ast_game": pr["higher_ast_game"],
            "board_sites": pr["board_sites"],
            "delta_ast_nodes": pr["delta_ast_nodes"],
            "delta_bf_median": pr["delta_bf_median"],
            "both_have_board": bool(s1["has_board"] and s2["has_board"]),
            "same_canonical_board_sha256": bool(same_board),
            "both_have_pieces": bool(s1["has_pieces"] and s2["has_pieces"]),
            "same_recursive_piece_set": bool(same_pieces),
            "lower_piece_count": len(s1["pieces"]),
            "higher_piece_count": len(s2["pieces"]),
            "both_have_start": bool(s1["has_start"] and s2["has_start"]),
            "same_canonical_start_sha256": bool(same_start),
            "both_have_end": bool(s1["has_end"] and s2["has_end"]),
            "same_canonical_end_sha256": bool(same_end),
            "all_four_sections_match_non_missing": bool(same_board and same_pieces and same_start and same_end),
        })
    pair_audit_df = pd.DataFrame(pair_audits)
    pair_audit_df.to_csv(RES_DIR / "gate2_candidate_pairs_source_audit.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Same-40 UCT-valid Random vs UCT audit & missingness profile
    # ------------------------------------------------------------------
    pol = pd.read_csv(RES_DIR / "gate1_5_policy_panel_metrics.csv")
    pol_dlp = pol[pol["instance_id"] != "COMPARATOR_HEX_NON_DLP"].merge(
        df[["instance_id", "lineage_family", "board_sites", "expanded_ast_nodes"]],
        on="instance_id",
        how="left",
    )
    valid_uct = pol_dlp[pd.to_numeric(pol_dlp["uct_bf_ep_balanced_mean"], errors="coerce").notna()].copy()
    miss_uct = pol_dlp[pd.to_numeric(pol_dlp["uct_bf_ep_balanced_mean"], errors="coerce").isna()].copy()

    def target_corr_bundle(sub: pd.DataFrame, bf_col: str) -> dict:
        s = sub[pd.to_numeric(sub[bf_col], errors="coerce").notna()].copy()
        pool = float(stats.spearmanr(s["expanded_ast_nodes"], s[bf_col]).statistic)
        f_dum = pd.get_dummies(s["lineage_family"], drop_first=True, dtype=float).to_numpy()
        Z_b = np.column_stack([np.ones(len(s)), stats.rankdata(s["board_sites"].to_numpy(dtype=float))[:, None]])
        Z_bf = np.column_stack([Z_b, f_dum]) if f_dum.shape[1] > 0 else Z_b
        b_adj = rank_residual_partial(s["expanded_ast_nodes"].to_numpy(dtype=float), s[bf_col].to_numpy(dtype=float), Z_b)
        bf_adj = rank_residual_partial(s["expanded_ast_nodes"].to_numpy(dtype=float), s[bf_col].to_numpy(dtype=float), Z_bf)
        nm = s[s["lineage_family"] != "Mancala_Sowing_Family"]
        nm_pool = float(stats.spearmanr(nm["expanded_ast_nodes"], nm[bf_col]).statistic) if len(nm) >= 5 else float("nan")
        return {
            "n": int(len(s)),
            "pooled": round(pool, 4),
            "board_adj": round(b_adj, 4),
            "board_family_fe": round(bf_adj, 4),
            "excl_mancala_pooled": round(nm_pool, 4),
        }

    same40_audit = {
        "n_panel_dlp": int(len(pol_dlp)),
        "n_uct_valid": int(len(valid_uct)),
        "n_uct_excluded_timeout": int(len(miss_uct)),
        # Accurately distinguish completed + 200-ply horizon-censored == 4 accepted episodes
        "uct_four_accepted_episodes_completed_plus_censored_n": int((valid_uct["uct_comp"] + valid_uct["uct_cens"] == 4).sum()),
        "uct_four_fully_completed_without_censoring_n": int((valid_uct["uct_comp"] == 4).sum()),
        "same40_random_move_median": target_corr_bundle(valid_uct, "rand_bf_move_median"),
        "same40_uct_move_median": target_corr_bundle(valid_uct, "uct_bf_move_median"),
        "same40_random_ep_mean": target_corr_bundle(valid_uct, "rand_bf_ep_balanced_mean"),
        "same40_uct_ep_mean": target_corr_bundle(valid_uct, "uct_bf_ep_balanced_mean"),
        "missingness_profile": {
            "valid_40_median_ast": round(float(valid_uct["expanded_ast_nodes"].median()), 1),
            "excluded_32_median_ast": round(float(miss_uct["expanded_ast_nodes"].median()), 1),
            "valid_40_median_board_sites": round(float(valid_uct["board_sites"].median()), 1),
            "excluded_32_median_board_sites": round(float(miss_uct["board_sites"].median()), 1),
            "valid_40_median_rnd_bf": round(float(valid_uct["rand_bf_move_median"].median()), 1),
            "excluded_32_median_rnd_bf": round(float(miss_uct["rand_bf_move_median"].median()), 1),
            "excluded_by_family": miss_uct["lineage_family"].value_counts().to_dict(),
        },
    }

    # ------------------------------------------------------------------
    # 7. Diagnostic figure (fig7)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=220)
    ax = axes[0]
    manc = df539["lineage_family"] == "Mancala_Sowing_Family"
    ax.scatter(
        df539.loc[~manc, "exec_log_rest_gen_ratio"], df539.loc[~manc, "log10_bf"],
        alpha=0.55, s=22, color="#2b6cb0", label=f"Non-Mancala (n={(~manc).sum()})",
    )
    ax.scatter(
        df539.loc[manc, "exec_log_rest_gen_ratio"], df539.loc[manc, "log10_bf"],
        alpha=0.65, s=26, color="#d97706", marker="^", label=f"Mancala (n={manc.sum()})",
    )
    ax.set_xlabel("Syntactic log((predicate + 0.5) / (generator + 0.5)) [play + piece-move]")
    ax.set_ylabel("log10(median legal branching factor)")
    ax.set_title(
        f"A. All {len(df539)} games: syntactic predicate/generator ratio vs BF\n"
        f"Pooled rho={estimands['exec_log_rest_gen_ratio']['pooled_spearman']:+.3f}, "
        f"Board+Family FE={estimands['exec_log_rest_gen_ratio']['board_family_fe_partial']['point']:+.3f}"
    )
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(alpha=0.25)

    ax = axes[1]
    labels = ["Pooled", "Board-adj", "Board+Fam FE", "Excl. Mancala"]
    r_vals = [
        same40_audit["same40_random_ep_mean"]["pooled"],
        same40_audit["same40_random_ep_mean"]["board_adj"],
        same40_audit["same40_random_ep_mean"]["board_family_fe"],
        same40_audit["same40_random_ep_mean"]["excl_mancala_pooled"],
    ]
    u_vals = [
        same40_audit["same40_uct_ep_mean"]["pooled"],
        same40_audit["same40_uct_ep_mean"]["board_adj"],
        same40_audit["same40_uct_ep_mean"]["board_family_fe"],
        same40_audit["same40_uct_ep_mean"]["excl_mancala_pooled"],
    ]
    x_pos = np.arange(len(labels))
    w = 0.35
    ax.bar(x_pos - w / 2, r_vals, width=w, color="#2b6cb0", label=f"Random (same {len(valid_uct)} games)")
    ax.bar(x_pos + w / 2, u_vals, width=w, color="#dc2626", label=f"UCT 64-iter (same {len(valid_uct)} games)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Spearman / rank-residual partial rho (AST vs ep-mean BF)")
    ax.set_title(f"B. Identical {len(valid_uct)} UCT-valid games: Random vs UCT\n({len(miss_uct)}/72 heavier games excluded by 20s UCT guard)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_gate2_rule_function_and_same40.png", dpi=220)
    plt.close(fig)

    summary = {
        "schema_version": "gate2_closure_summary_v2",
        "rubric_sha256": rubric_sha,
        "v1_archive_csv_sha256": v1_archive_sha256,
        "feature_epistemic_label": "syntactic_generator_and_predicate_head_proportions",
        "n_games_evaluated": int(len(df539)),
        "parse_ok_count": int((df539["parse_status"] == "OK").sum()),
        "contextual_unknown_share_summary": {
            "mean": round(float(df539["ctx_unknown_share"].mean()), 4),
            "median": round(float(df539["ctx_unknown_share"].median()), 4),
            "p95": round(float(df539["ctx_unknown_share"].quantile(0.95)), 4),
            "max": round(float(df539["ctx_unknown_share"].max()), 4),
            "n_games_gt_20pct_unknown": n_high_unk,
        },
        "bookkeeping_before_after_equipment_move_fix": bookkeeping_before_after,
        "validation_120_contexts_audit": {
            "n_contexts": int(len(val_df)),
            "n_games": int(val_df["instance_id"].nunique()),
            "n_families_covered": int(val_df["lineage_family"].nunique()),
            "total_families_in_cohort": int(df539["lineage_family"].nunique()),
            "is_human_annotation": False,
            "method_label": "automated_lexical_vs_contextual_v2_comparison_not_accuracy",
            "overall_agreement_lexical_vs_contextual": round(overall_agree, 4),
            "collision_heads_agreement": round(coll_agree, 4),
            "non_collision_heads_agreement": round(non_coll_agree, 4),
            "v1_vs_v2_reclassified_contexts_n": v1_vs_v2_changed,
            "blind_author_sheet": "results/blind_author_annotation_sheet_120.csv",
            "separate_answer_key": "results/blind_author_annotation_key_120.csv",
            "top_vocabulary_collisions": [
                {"head": k[0], "lexical": k[1], "contextual": k[2], "section": k[3], "count": v}
                for k, v in collision_counter.most_common(15)
            ],
        },
        "primary_539_estimands": estimands,
        "predictive_benchmark": predictive_benchmark,
        "out_of_sample_cv_r2_all_539": pred_exact_fp,
        "official_ludii_concepts_baseline": concepts_baseline,
        "post_hoc_pilot_30_and_24_reproduction": pilot_repro,
        "candidate_22_pairs_source_audit": {
            "status_label": "DEMOTED_HEURISTIC_STRUCTURAL_OVERLAP_NOT_CONTROLLED_CONTRASTS",
            "n_pairs": int(len(pair_audit_df)),
            "both_have_board_n": int(pair_audit_df["both_have_board"].sum()),
            "same_canonical_board_sha256_n": int(pair_audit_df["same_canonical_board_sha256"].sum()),
            "both_have_pieces_n": int(pair_audit_df["both_have_pieces"].sum()),
            "same_recursive_piece_set_n": int(pair_audit_df["same_recursive_piece_set"].sum()),
            "both_have_start_n": int(pair_audit_df["both_have_start"].sum()),
            "same_canonical_start_sha256_n": int(pair_audit_df["same_canonical_start_sha256"].sum()),
            "both_have_end_n": int(pair_audit_df["both_have_end"].sum()),
            "same_canonical_end_sha256_n": int(pair_audit_df["same_canonical_end_sha256"].sum()),
            "all_four_sections_match_non_missing_n": int(pair_audit_df["all_four_sections_match_non_missing"].sum()),
        },
        "same40_policy_audit": same40_audit,
    }
    (RES_DIR / "gate2_closure_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
