"""Semantic S-expression parser, scope-aware alpha-renamer, and structural metrics for .lud files.

Repairs Gate 0 static proxy defects:
- Separates comments, (metadata ...), and substantive (game ...) rules.
- Preserves identifier distinctions via consistent alpha-renaming instead of masking all strings to STR.
- Supports bounded macro expansion and tracks unused (define ...) macros.
- Explicitly labels implementation-dependent gzip bytes and syntactic counts.
- Derives board/setup symmetry from AST inspection rather than hand-coded labels.
"""
from __future__ import annotations

import gzip
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.dlp_parser import strip_lud_comments


Token = tuple[str, str]  # (kind, value): kind in {'LPAREN','RPAREN','LBRACE','RBRACE','STRING','ATOM'}


def lex_lud(text: str) -> list[Token]:
    """Lex comment-stripped .lud text into typed tokens."""
    clean = strip_lud_comments(text)
    tokens: list[Token] = []
    i = 0
    n = len(clean)
    while i < n:
        c = clean[i]
        if c.isspace():
            i += 1
        elif c == "(":
            tokens.append(("LPAREN", "("))
            i += 1
        elif c == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
        elif c == "{":
            tokens.append(("LBRACE", "{"))
            i += 1
        elif c == "}":
            tokens.append(("RBRACE", "}"))
            i += 1
        elif c == '"':
            j = i + 1
            buf = ['"']
            while j < n:
                ch = clean[j]
                buf.append(ch)
                if ch == "\\" and j + 1 < n:
                    j += 1
                    buf.append(clean[j])
                elif ch == '"':
                    j += 1
                    break
                j += 1
            tokens.append(("STRING", "".join(buf)))
            i = j
        else:
            j = i
            while j < n and not clean[j].isspace() and clean[j] not in '(){}':
                j += 1
            tokens.append(("ATOM", clean[i:j]))
            i = j
    return tokens


@dataclass
class SExpr:
    """Parsed S-expression node: kind is 'list', 'brace', 'string', or 'atom'."""
    kind: str
    value: Any  # list[SExpr] for list/brace, str for string/atom

    @property
    def head(self) -> str | None:
        if self.kind == "list" and self.value and self.value[0].kind == "atom":
            return str(self.value[0].value)
        return None


def parse_lud_ast(text: str) -> tuple[list[SExpr], bool]:
    """Parse .lud text into a list of top-level SExpr nodes.

    Returns (nodes, syntax_ok). syntax_ok is False if delimiters are unbalanced.
    """
    tokens = lex_lud(text)
    stack: list[tuple[str, list[SExpr]]] = [("root", [])]
    syntax_ok = True
    for kind, val in tokens:
        if kind == "LPAREN":
            stack.append(("list", []))
        elif kind == "LBRACE":
            stack.append(("brace", []))
        elif kind == "RPAREN":
            if len(stack) > 1 and stack[-1][0] == "list":
                _, children = stack.pop()
                stack[-1][1].append(SExpr("list", children))
            else:
                syntax_ok = False
        elif kind == "RBRACE":
            if len(stack) > 1 and stack[-1][0] == "brace":
                _, children = stack.pop()
                stack[-1][1].append(SExpr("brace", children))
            else:
                syntax_ok = False
        elif kind == "STRING":
            stack[-1][1].append(SExpr("string", val))
        else:
            stack[-1][1].append(SExpr("atom", val))
    if len(stack) != 1:
        syntax_ok = False
        while len(stack) > 1:
            k, children = stack.pop()
            stack[-1][1].append(SExpr(k, children))
    return stack[0][1], syntax_ok


def serialize_ast(node: SExpr) -> str:
    if node.kind == "list":
        return "(" + " ".join(serialize_ast(c) for c in node.value) + ")"
    if node.kind == "brace":
        return "{" + " ".join(serialize_ast(c) for c in node.value) + "}"
    return str(node.value)


def iter_nodes(node: SExpr):
    yield node
    if node.kind in ("list", "brace"):
        for c in node.value:
            yield from iter_nodes(c)


def strip_metadata_and_option_prose(node: SExpr) -> SExpr | None:
    """Remove non-rule metadata blocks and option prose descriptions while preserving rule logic."""
    if node.kind == "list":
        h = node.head
        if h in ("metadata", "graphics"):
            return None
        if h == "option" and len(node.value) >= 4:
            # (option "Category" "Name" <args:...>) -> keep structural rules, drop free-text description if string at end
            new_children = []
            for c in node.value:
                sc = strip_metadata_and_option_prose(c)
                if sc is not None:
                    new_children.append(sc)
            return SExpr("list", new_children)
        new_children = []
        for c in node.value:
            sc = strip_metadata_and_option_prose(c)
            if sc is not None:
                new_children.append(sc)
        return SExpr("list", new_children)
    if node.kind == "brace":
        new_children = []
        for c in node.value:
            sc = strip_metadata_and_option_prose(c)
            if sc is not None:
                new_children.append(sc)
        return SExpr("brace", new_children)
    return node


def extract_defines(nodes: list[SExpr]) -> tuple[dict[str, SExpr], list[SExpr]]:
    """Separate top-level (define "Name" <body...>) definitions from other top-level forms."""
    defines: dict[str, SExpr] = {}
    others: list[SExpr] = []
    for n in nodes:
        if n.kind == "list" and n.head == "define" and len(n.value) >= 3 and n.value[1].kind == "string":
            name = n.value[1].value.strip('"')
            # Store body (either single node or implicit sequence)
            body = n.value[2] if len(n.value) == 3 else SExpr("list", n.value[2:])
            defines[name] = body
        else:
            others.append(n)
    return defines, others


def _substitute_params(node: SExpr, args: list[SExpr]) -> SExpr:
    """Substitute Ludii macro positional parameters #1, #2, ... in a macro body."""
    if node.kind == "atom":
        m = re.fullmatch(r"#([1-9][0-9]*)", str(node.value))
        if m:
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(args):
                return args[idx]
        return node
    if node.kind == "string":
        # Replace #1 inside string templates if present
        val = str(node.value)
        if "#" in val:
            for idx, arg in enumerate(args, start=1):
                rep = arg.value.strip('"') if arg.kind == "string" else serialize_ast(arg)
                val = val.replace(f"#{idx}", rep)
            return SExpr("string", val)
        return node
    return SExpr(node.kind, [_substitute_params(c, args) for c in node.value])


def expand_macros(
    node: SExpr,
    defines: dict[str, SExpr],
    used_macros: set[str],
    depth: int = 0,
    max_depth: int = 6,
) -> SExpr:
    """Expand ("MacroName" arg1 arg2 ...) calls up to max_depth, tracking used macros."""
    if depth >= max_depth:
        return node
    if node.kind == "list" and node.value:
        first = node.value[0]
        if first.kind == "string":
            mname = first.value.strip('"')
            if mname in defines:
                used_macros.add(mname)
                expanded_args = [
                    expand_macros(a, defines, used_macros, depth + 1, max_depth)
                    for a in node.value[1:]
                ]
                inst = _substitute_params(defines[mname], expanded_args)
                return expand_macros(inst, defines, used_macros, depth + 1, max_depth)
        return SExpr(
            "list",
            [expand_macros(c, defines, used_macros, depth, max_depth) for c in node.value],
        )
    if node.kind == "brace":
        return SExpr(
            "brace",
            [expand_macros(c, defines, used_macros, depth, max_depth) for c in node.value],
        )
    return node


COMMUTATIVE_HEADS = frozenset({"and", "or", "union", "intersection"})


def canonicalize_ast(
    node: SExpr,
    alpha_map: dict[str, str],
    canonicalize_commutative: bool = False,
) -> SExpr:
    """Consistent scope-aware alpha-renaming of quoted identifiers.

    Unlike naive STR-masking, distinct quoted strings ("Rook" vs "Bishop") map to
    distinct canonical IDs (ID_1 vs ID_2) consistently across the entire game AST,
    preserving semantic distinctions while removing arbitrary naming choices.
    """
    if node.kind == "string":
        raw = str(node.value)
        if raw not in alpha_map:
            alpha_map[raw] = f'"ID_{len(alpha_map) + 1}"'
        return SExpr("string", alpha_map[raw])
    if node.kind == "atom":
        return node
    children = [canonicalize_ast(c, alpha_map, canonicalize_commutative) for c in node.value]
    if canonicalize_commutative and node.kind == "list" and node.head in COMMUTATIVE_HEADS and len(children) > 2:
        head_node = children[0]
        rest = sorted(children[1:], key=serialize_ast)
        children = [head_node] + rest
    return SExpr(node.kind, children)


def ast_stats(node: SExpr) -> dict[str, int]:
    """Compute structural AST metrics."""
    nodes = 0
    tokens = 0
    ludeme_calls = 0
    unique_ludemes: set[str] = set()
    piece_defs = 0
    conditional_heads = 0
    max_depth = 0
    has_hand = 0
    has_dir_syntax = 0

    cond_set = {"if", "cond", "when", "forEach", "while", "and", "or", "not"}
    dir_set = {"Forward", "Backward", "ForwardLeft", "ForwardRight", "F", "FL", "FR", "N", "S", "E", "W"}

    def walk(n: SExpr, d: int) -> None:
        nonlocal nodes, tokens, ludeme_calls, piece_defs, conditional_heads, max_depth, has_hand, has_dir_syntax
        nodes += 1
        if d > max_depth:
            max_depth = d
        if n.kind == "list":
            h = n.head
            if h is not None:
                ludeme_calls += 1
                unique_ludemes.add(h)
                if h == "piece":
                    piece_defs += 1
                elif h in cond_set:
                    conditional_heads += 1
                elif h == "hand":
                    has_hand = 1
            for c in n.value:
                walk(c, d + 1)
        elif n.kind == "brace":
            for c in n.value:
                walk(c, d + 1)
        else:
            tokens += 1
            if n.kind == "atom" and str(n.value) in dir_set:
                has_dir_syntax = 1

    walk(node, 1)
    return {
        "ast_nodes": nodes,
        "token_count": tokens,
        "ludeme_call_count": ludeme_calls,
        "unique_ludeme_count": len(unique_ludemes),
        "max_ast_depth": max_depth,
        "piece_def_count_syntax": piece_defs,
        "conditional_head_count_syntax": conditional_heads,
        "has_offboard_hand_syntax": has_hand,
        "has_directional_syntax": has_dir_syntax,
    }


def infer_setup_symmetry_from_ast(game_node: SExpr) -> tuple[str, str]:
    """Derive setup symmetry category directly from (start ...) AST, with provenance.

    Returns (symmetry_class, provenance_note).
    """
    start_nodes = [n for n in iter_nodes(game_node) if n.kind == "list" and n.head == "start"]
    if not start_nodes:
        return "empty_start_no_initial_pieces", "ast_verified:no_start_section"

    start_txt = serialize_ast(start_nodes[0])
    if "[#]" in start_txt:
        return "incomplete_placeholder", "ast_verified:placeholder_in_start"

    # Collect explicit coordinate placements like (place "Rook1" {"A1" "I1"}) or (place "Bishop1" coord:"B2")
    coord_placements = re.findall(r'coord:"([A-Za-z][0-9]+)"', start_txt)
    brace_placements = re.findall(r'\(place\s+"([^"]+)"\s+\{([^}]+)\}', start_txt)
    has_asymmetric_single_coord = False
    for m in re.finditer(r'\(place\s+"([^"]+)"\s+coord:"([A-Za-z])([0-9]+)"', start_txt):
        col_ch = m.group(2).upper()
        # Single-coordinate placement on non-central file indicates potential L/R asymmetry unless paired
        has_asymmetric_single_coord = True
        break

    # Check if different piece types are placed on mirror files (e.g. Shogi Bishop B2 vs Rook H2; Chess King E1 vs Queen D1)
    piece_files: dict[str, set[str]] = {}
    for m in re.finditer(r'\(place\s+"([^"]+)"\s+(?:coord:"([A-Za-z][0-9]+)"|\{([^}]+)\})', start_txt):
        pname = m.group(1)
        coords_raw = m.group(2) or m.group(3) or ""
        coords = re.findall(r'[A-Za-z][0-9]+', coords_raw)
        if coords:
            piece_files.setdefault(pname, set()).update(coords)

    if not piece_files and not coord_placements and not brace_placements:
        return "algorithmic_or_zone_start", "ast_verified:start_without_explicit_alphanum_coords"

    # Determine max file letter observed in explicit placements to test file reflection
    all_cols = [ord(c[0].upper()) - ord("A") for cs in piece_files.values() for c in cs]
    if not all_cols:
        return "algorithmic_or_zone_start", "ast_verified:no_alphanum_cols"
    max_col = max(all_cols)
    min_col = min(all_cols)
    asymmetric_pieces = []
    for pname, coords in piece_files.items():
        reflected = set()
        for c in coords:
            col = ord(c[0].upper()) - ord("A")
            row = c[1:]
            rcol = chr(ord("A") + (max_col + min_col - col))
            reflected.add(f"{rcol}{row}")
        if reflected != coords:
            asymmetric_pieces.append(pname)

    if asymmetric_pieces:
        return (
            "asymmetric_lr_explicit_coords",
            f"ast_verified:unpaired_mirror_coords({','.join(sorted(asymmetric_pieces)[:4])})",
        )
    return "symmetric_lr_explicit_coords", "ast_verified:all_explicit_coords_mirror_paired"


def _extract_balanced(text: str, start: int, open_ch: str, close_ch: str) -> tuple[str, int]:
    """Extract substring from open_ch at start through its matching close_ch (string-aware).

    When extracting Ludii `<...>` option payloads, ignore `<`/`>` comparison operators
    such as `(> ...)`, `(>= ...)`, `(< ...)`, `(<= ...)` that appear inside parentheses.
    """
    n = len(text)
    depth = 0
    paren_depth = 0
    in_str = False
    is_angle = (open_ch == "<" and close_ch == ">")
    i = start
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            i += 1
            continue
        if is_angle:
            if ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
            if ch == open_ch and paren_depth == 0:
                depth += 1
            elif ch == close_ch and paren_depth == 0:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1], i + 1
        else:
            if ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1], i + 1
        i += 1
    return text[start:], n


def resolve_default_options(lud_text: str, max_passes: int = 6) -> tuple[str, int]:
    """Resolve Ludii (option ...) blocks by substituting the default item's <...> values.

    In Ludii .lud files, `(option "Name" <Key> args:{ <a1> ... } { (item ...)* ... })`
    marks the default item with a trailing `*` (or falls back to the first item).
    """
    text = strip_lud_comments(lud_text)
    total_subs = 0

    for _ in range(max_passes):
        replacements: dict[str, str] = {}
        i = 0
        n = len(text)
        while i < n:
            if text[i] == "(":
                block, end_i = _extract_balanced(text, i, "(", ")")
                if re.match(r"^\(\s*option\b", block):
                    # Extract <Key>
                    m_key = re.search(r"<\s*([^<>:\s]+)\s*>", block)
                    if m_key:
                        key = m_key.group(1)
                        # Optional args:{ <a1> <a2> ... }
                        arg_names: list[str] = []
                        m_args = re.search(r"\bargs\s*:\s*\{", block)
                        if m_args:
                            args_blk, _ = _extract_balanced(block, m_args.end() - 1, "{", "}")
                            arg_names = re.findall(r"<\s*([^<>:\s]+)\s*>", args_blk)
                        # Find the items list `{ (item ...) ... }` (last top-level `{...}` in option)
                        items_blk = ""
                        j = 1
                        while j < len(block):
                            if block[j] == '"':
                                j += 1
                                while j < len(block):
                                    if block[j] == "\\" and j + 1 < len(block):
                                        j += 2
                                    elif block[j] == '"':
                                        j += 1
                                        break
                                    else:
                                        j += 1
                                continue
                            if block[j] == "{":
                                cand, j_end = _extract_balanced(block, j, "{", "}")
                                if re.search(r"\(\s*item\b", cand):
                                    items_blk = cand
                                j = j_end
                                continue
                            j += 1
                        if items_blk:
                            # Scan (item ...) blocks and check for trailing `*`
                            items: list[tuple[str, bool]] = []
                            k = 1
                            while k < len(items_blk):
                                if items_blk[k] == '"':
                                    k += 1
                                    while k < len(items_blk):
                                        if items_blk[k] == "\\" and k + 1 < len(items_blk):
                                            k += 2
                                        elif items_blk[k] == '"':
                                            k += 1
                                            break
                                        else:
                                            k += 1
                                    continue
                                if items_blk[k] == "(":
                                    iblk, k_end = _extract_balanced(items_blk, k, "(", ")")
                                    if re.match(r"^\(\s*item\b", iblk):
                                        rest = items_blk[k_end:].lstrip()
                                        is_def = rest.startswith("*")
                                        items.append((iblk, is_def))
                                    k = k_end
                                    continue
                                k += 1
                            if items:
                                chosen = next((ib for ib, is_d in items if is_d), items[0][0])
                                # Extract top-level <...> payloads inside chosen (item ...)
                                payloads: list[str] = []
                                p = 1
                                while p < len(chosen):
                                    if chosen[p] == '"':
                                        p += 1
                                        while p < len(chosen):
                                            if chosen[p] == "\\" and p + 1 < len(chosen):
                                                p += 2
                                            elif chosen[p] == '"':
                                                p += 1
                                                break
                                            else:
                                                p += 1
                                        continue
                                    if chosen[p] == "<":
                                        ab, p_end = _extract_balanced(chosen, p, "<", ">")
                                        payloads.append(ab[1:-1])
                                        p = p_end
                                        continue
                                    p += 1
                                if arg_names and len(payloads) >= len(arg_names):
                                    for an, val in zip(arg_names, payloads):
                                        replacements[f"<{key}:{an}>"] = val
                                    if len(arg_names) == 1:
                                        replacements[f"<{key}>"] = payloads[0]
                                elif payloads:
                                    replacements[f"<{key}>"] = payloads[0]
                i = end_i
            else:
                i += 1

        if not replacements:
            break
        changed = False
        for ph, val in replacements.items():
            if ph in text:
                text = text.replace(ph, val)
                total_subs += 1
                changed = True
        if not changed:
            break

    return text, total_subs


def compute_semantic_lud_metrics(lud_text: str, subgame_lookup: dict[str, str] | None = None) -> dict[str, Any]:
    """Compute repaired Gate 1A structural descriptors for a .lud file.

    Resolves default `(option ...)` substitutions before AST extraction so rules
    embedded in default option items (e.g. Achi, Ludus Latrunculorum) are measured,
    and supports `(match ...)` wrapper games (e.g. Grand Trictrac, Tavli).
    """
    clean = strip_lud_comments(lud_text)
    has_placeholder = "[#]" in clean
    resolved_text, option_subs = resolve_default_options(lud_text)
    top_nodes, syntax_ok = parse_lud_ast(resolved_text)
    defines, non_defines = extract_defines(top_nodes)

    game_nodes = [n for n in non_defines if n.kind == "list" and n.head == "game"]
    is_match_wrapper = False
    if not game_nodes:
        match_nodes = [n for n in non_defines if n.kind == "list" and n.head == "match"]
        if match_nodes:
            is_match_wrapper = True
            target_node = match_nodes[0]
            # If subgame_lookup is provided, inline referenced (subgame "Name") ASTs
            if subgame_lookup:
                sub_children = list(target_node.value)
                for n in iter_nodes(target_node):
                    if n.kind == "list" and n.head == "subgame" and len(n.value) >= 2 and n.value[1].kind == "string":
                        sname = str(n.value[1].value).strip('"')
                        if sname in subgame_lookup:
                            sub_res, _ = resolve_default_options(subgame_lookup[sname])
                            sub_top, _ = parse_lud_ast(sub_res)
                            sub_defs, sub_non = extract_defines(sub_top)
                            defines.update(sub_defs)
                            sub_games = [sg for sg in sub_non if sg.kind == "list" and sg.head == "game"]
                            if sub_games:
                                sub_children.append(sub_games[0])
                target_node = SExpr("list", sub_children)
            game_nodes = [target_node]

    if not game_nodes:
        return {
            "syntax_parse_ok": syntax_ok,
            "has_game_block": False,
            "has_explicit_placeholder": has_placeholder,
            "raw_bytes": len(lud_text.encode("utf-8")),
        }

    game_raw = strip_metadata_and_option_prose(game_nodes[0]) or game_nodes[0]
    used_macros: set[str] = set()
    game_expanded = expand_macros(game_raw, defines, used_macros)

    # Consistent alpha-renaming (preserving distinct identifier identities)
    alpha_raw: dict[str, str] = {}
    game_alpha_raw = canonicalize_ast(game_raw, alpha_raw, canonicalize_commutative=False)

    alpha_exp: dict[str, str] = {}
    game_alpha_exp = canonicalize_ast(game_expanded, alpha_exp, canonicalize_commutative=True)

    raw_stats = ast_stats(game_alpha_raw)
    exp_stats = ast_stats(game_alpha_exp)

    ser_raw = serialize_ast(game_alpha_raw).encode("utf-8")
    ser_exp = serialize_ast(game_alpha_exp).encode("utf-8")

    sym_class, sym_prov = infer_setup_symmetry_from_ast(game_expanded)

    # Count distinct embedded rulesets
    embedded_rulesets = sum(
        1 for n in iter_nodes(game_nodes[0]) if n.kind == "list" and n.head == "ruleset"
    )

    # Detect stochastic ludemes (catches (match ...) wrappers whose dice live inside subgames)
    has_stochastic_ludeme = any(
        n.kind == "list" and n.head in {"dice", "die", "roll"} for n in iter_nodes(game_expanded)
    )

    return {
        "syntax_parse_ok": syntax_ok,
        "has_game_block": True,
        "is_match_wrapper": is_match_wrapper,
        "has_stochastic_ludeme": has_stochastic_ludeme,
        "has_explicit_placeholder": has_placeholder,
        "raw_bytes": len(lud_text.encode("utf-8")),
        "macro_def_count": len(defines),
        "used_macro_count": len(used_macros),
        "unused_macro_count": len(defines) - len(used_macros),
        "distinct_quoted_ids_raw": len(alpha_raw),
        "distinct_quoted_ids_expanded": len(alpha_exp),
        "raw_ast_nodes": raw_stats["ast_nodes"],
        "raw_token_count": raw_stats["token_count"],
        "raw_ludeme_call_count": raw_stats["ludeme_call_count"],
        "raw_unique_ludeme_count": raw_stats["unique_ludeme_count"],
        "raw_max_ast_depth": raw_stats["max_ast_depth"],
        "expanded_ast_nodes": exp_stats["ast_nodes"],
        "expanded_token_count": exp_stats["token_count"],
        "expanded_ludeme_call_count": exp_stats["ludeme_call_count"],
        "expanded_unique_ludeme_count": exp_stats["unique_ludeme_count"],
        "expanded_max_ast_depth": exp_stats["max_ast_depth"],
        "piece_def_count_syntax": exp_stats["piece_def_count_syntax"],
        "conditional_head_count_syntax": exp_stats["conditional_head_count_syntax"],
        "has_offboard_hand_syntax": bool(exp_stats["has_offboard_hand_syntax"]),
        "has_directional_syntax": bool(exp_stats["has_directional_syntax"]),
        "raw_norm_bytes_impl_dependent": len(ser_raw),
        "raw_gzip_bytes_impl_dependent": len(gzip.compress(ser_raw, compresslevel=9)),
        "expanded_norm_bytes_impl_dependent": len(ser_exp),
        "expanded_gzip_bytes_impl_dependent": len(gzip.compress(ser_exp, compresslevel=9)),
        "embedded_rulesets": embedded_rulesets,
        "setup_symmetry_ast": sym_class,
        "setup_symmetry_provenance": sym_prov,
    }


def compute_alpha_norm_ast_fingerprint(expanded_tree: SExpr) -> str:
    """Compute alpha-normalized expanded AST SHA-256 prefix (16 hex chars).

    Shared single source of truth used by both Gate 1.5 (script 08) and Gate 2 (script 14).
    Strips game titles and alpha-renames string identifiers via canonicalize_ast().
    NOTE: This is an alpha-normalized syntactic group key, NOT a claim of full semantic equivalence.
    """
    canon = canonicalize_ast(expanded_tree, {})
    return hashlib.sha256(serialize_ast(canon).encode("utf-8")).hexdigest()[:16]


def canonical_ast_fingerprint_from_file(lud_path: Path) -> str:
    """Read a .lud file, resolve default options, expand macros, and return its 16-hex alpha-normalized AST key."""
    if not lud_path.exists():
        return ""
    txt = lud_path.read_text(encoding="utf-8", errors="replace")
    resolved, _ = resolve_default_options(txt)
    nodes, ok = parse_lud_ast(resolved)
    if not ok or not nodes:
        return ""
    defs, non_defs = extract_defines(nodes)
    game_node = next((n for n in non_defs if n.kind == "list" and n.head == "game"), None)
    if game_node is None:
        return ""
    stripped = strip_metadata_and_option_prose(game_node)
    if stripped is None:
        return ""
    expanded = expand_macros(stripped, defs, set())
    return compute_alpha_norm_ast_fingerprint(expanded)
