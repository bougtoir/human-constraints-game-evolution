"""Clean MySQL dump parser and .lud S-expression utilities for DLP Gate 0."""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Iterator


def iter_mysql_insert_rows(sql_text: str, table_name: str) -> Iterator[list[str | None]]:
    """Yield parsed value lists for all INSERT INTO `table_name` statements."""
    pattern = re.compile(
        rf"INSERT INTO `{re.escape(table_name)}`(?:\s*\([^)]+\))?\s*VALUES\s*",
        flags=re.IGNORECASE,
    )
    pos = 0
    n = len(sql_text)
    while True:
        m = pattern.search(sql_text, pos)
        if not m:
            break
        i = m.end()
        while i < n:
            while i < n and sql_text[i] in " \t\r\n,":
                i += 1
            if i >= n or sql_text[i] == ";":
                i += 1
                break
            if sql_text[i] != "(":
                break
            i += 1
            row: list[str | None] = []
            while i < n:
                while i < n and sql_text[i] in " \t\r\n":
                    i += 1
                if i >= n:
                    break
                ch = sql_text[i]
                if ch == ")":
                    i += 1
                    break
                if ch == "'":
                    i += 1
                    buf: list[str] = []
                    while i < n:
                        c = sql_text[i]
                        if c == "\\":
                            if i + 1 < n:
                                nxt = sql_text[i + 1]
                                esc_map = {
                                    "n": "\n",
                                    "r": "\r",
                                    "t": "\t",
                                    "0": "\0",
                                    "'": "'",
                                    '"': '"',
                                    "\\": "\\",
                                }
                                buf.append(esc_map.get(nxt, nxt))
                                i += 2
                            else:
                                i += 1
                        elif c == "'":
                            if i + 1 < n and sql_text[i + 1] == "'":
                                buf.append("'")
                                i += 2
                            else:
                                i += 1
                                break
                        else:
                            buf.append(c)
                            i += 1
                    row.append("".join(buf))
                else:
                    start = i
                    while i < n and sql_text[i] not in ",)":
                        i += 1
                    token = sql_text[start:i].strip()
                    if token.upper() == "NULL":
                        row.append(None)
                    else:
                        row.append(token)
                while i < n and sql_text[i] in " \t\r\n":
                    i += 1
                if i < n and sql_text[i] == ",":
                    i += 1
                elif i < n and sql_text[i] == ")":
                    i += 1
                    break
            yield row
        pos = i


def parse_table_schemas(sql_text: str) -> dict[str, list[str]]:
    """Return mapping of table_name -> ordered list of column names."""
    schemas: dict[str, list[str]] = {}
    for m in re.finditer(
        r"CREATE TABLE IF NOT EXISTS `([^`]+)`\s*\((.*?)\)\s*ENGINE=",
        sql_text,
        flags=re.S,
    ):
        tname, body = m.group(1), m.group(2)
        cols = re.findall(r"^\s*`([^`]+)`\s+", body, flags=re.M)
        schemas[tname] = cols
    return schemas


def load_mysql_dump_to_sqlite(sql_path: Path, db_path: Path) -> dict[str, int]:
    """Convert phpMyAdmin MySQL dump into a local SQLite database for auditing."""
    sql_text = sql_path.read_text(encoding="utf-8", errors="replace")
    schemas = parse_table_schemas(sql_text)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    counts: dict[str, int] = {}
    try:
        cur = conn.cursor()
        for tname, cols in schemas.items():
            col_defs = ", ".join(f'"{c}" TEXT' for c in cols)
            cur.execute(f'CREATE TABLE "{tname}" ({col_defs})')
            placeholders = ", ".join("?" for _ in cols)
            rows = []
            for r in iter_mysql_insert_rows(sql_text, tname):
                if len(r) == len(cols):
                    rows.append(r)
            if rows:
                cur.executemany(
                    f'INSERT INTO "{tname}" VALUES ({placeholders})', rows
                )
            counts[tname] = len(rows)
        conn.commit()
    finally:
        conn.close()
    return counts


def strip_lud_comments(text: str) -> str:
    """Remove // line comments and /* */ block comments outside double quotes."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
        else:
            if c == '"':
                in_str = True
                out.append(c)
                i += 1
            elif c == "/" and i + 1 < n and text[i + 1] == "/":
                while i < n and text[i] != "\n":
                    i += 1
            elif c == "/" and i + 1 < n and text[i + 1] == "*":
                i += 2
                while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                    i += 1
                i += 2
            else:
                out.append(c)
                i += 1
    return "".join(out)


def tokenize_lud(text: str) -> list[str]:
    """Tokenize a .lud file into parentheses, quoted strings, and atoms."""
    clean = strip_lud_comments(text)
    tokens: list[str] = []
    i = 0
    n = len(clean)
    while i < n:
        c = clean[i]
        if c in " \t\r\n":
            i += 1
        elif c in "(){}":
            tokens.append(c)
            i += 1
        elif c == '"':
            start = i
            i += 1
            while i < n:
                if clean[i] == "\\" and i + 1 < n:
                    i += 2
                elif clean[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            tokens.append(clean[start:i])
        else:
            start = i
            while i < n and clean[i] not in ' \t\r\n(){}"':
                i += 1
            tokens.append(clean[start:i])
    return tokens


def extract_lud_section(text: str, head: str) -> str | None:
    """Extract the first balanced S-expression starting with `(head ...)`."""
    clean = strip_lud_comments(text)
    m = re.search(rf"\(\s*{re.escape(head)}\b", clean)
    if not m:
        return None
    start = m.start()
    depth = 0
    in_str = False
    i = start
    n = len(clean)
    while i < n:
        c = clean[i]
        if in_str:
            if c == "\\" and i + 1 < n:
                i += 2
                continue
            if c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    return clean[start : i + 1]
        i += 1
    return None
