"""Deterministic schema linking (lexical IDF + value matching + FK-graph expansion) for large databases."""

from __future__ import annotations

import math
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field

from sql_r1.verifier import _split_top_level_statements, _unquote_identifier

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "by", "from", "with",
        "and", "or", "is", "are", "was", "were", "be", "been", "being", "have", "has",
        "had", "do", "does", "did", "what", "which", "who", "whom", "whose", "where",
        "when", "why", "how", "all", "any", "each", "every", "some", "no", "not",
        "than", "then", "that", "this", "these", "those", "their", "its", "it",
        "show", "list", "find", "get", "give", "return", "display", "tell", "me",
        "many", "much", "total", "number", "count", "average", "avg", "sum", "min",
        "max", "top", "most", "least", "highest", "lowest", "greater", "less",
        "between", "per", "over", "under", "more", "order", "ordered", "sort",
        "sorted", "desc", "asc", "table", "tables", "database", "query", "sql",
    }
)

_CREATE_TABLE_RE = re.compile(
    r"^\s*CREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    r"([\"`\[]?[\w]+[\"`\]]?)",
    re.IGNORECASE,
)
_INSERT_INTO_RE = re.compile(
    r"^\s*INSERT\s+(?:OR\s+\w+\s+)?INTO\s+([\"`\[]?[\w]+[\"`\]]?)",
    re.IGNORECASE,
)
_FK_REF_RE = re.compile(
    r"\bREFERENCES\s+([\"`\[]?[\w]+[\"`\]]?)",
    re.IGNORECASE,
)
_SINGLE_QUOTED_STR_RE = re.compile(r"'((?:''|[^'])*)'")


@dataclass
class TableArtifact:
    """Structured representation of one table's DDL, seed rows, columns, and FK edges."""

    name: str
    name_lower: str
    ddl: str
    order_index: int
    inserts: list[str] = field(default_factory=list)
    columns: set[str] = field(default_factory=set)
    foreign_keys: set[str] = field(default_factory=set)
    sample_values: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class SchemaLinkResult:
    """Output of schema linking containing the pruned SQLite context and diagnostic scores."""

    pruned_context: str
    selected_tables: list[str]
    total_tables: int
    was_pruned: bool
    table_scores: dict[str, float]
    fk_expanded_tables: list[str]


def _stem_token(tok: str) -> str:
    """Lightweight deterministic plural/inflection normalization without external NLP libs."""
    t = tok.lower()
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith(("ses", "xes", "zes", "ches", "shes")):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def tokenize_identifier(text: str) -> list[str]:
    """Split camelCase, snake_case, and punctuation into normalized stemmed tokens."""
    if not text:
        return []
    # Split camelCase boundaries (e.g., orderItems -> order Items)
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    raw_tokens = re.findall(r"[A-Za-z0-9]+", spaced)
    tokens: list[str] = []
    for raw in raw_tokens:
        low = raw.lower()
        if len(low) <= 1 or low in _STOPWORDS:
            continue
        stemmed = _stem_token(low)
        tokens.append(stemmed)
        if stemmed != low:
            tokens.append(low)
    return tokens


def _extract_columns_from_ddl(ddl: str) -> set[str]:
    """Extract column names from a single CREATE TABLE DDL block."""
    open_idx = ddl.find("(")
    close_idx = ddl.rfind(")")
    if open_idx == -1 or close_idx <= open_idx:
        return set()
    body = ddl[open_idx + 1 : close_idx]
    constraint_starts = {"primary", "foreign", "unique", "check", "constraint"}

    cols: set[str] = set()
    depth = 0
    buf: list[str] = []
    parts: list[str] = []
    for ch in body:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())

    for col_def in parts:
        m = re.match(r"^([\"`\[]?[\w]+[\"`\]]?)", col_def)
        if m:
            col = _unquote_identifier(m.group(1))
            if col and col not in constraint_starts:
                cols.add(col)
    return cols


def parse_sql_context_tables(sql_context: str) -> tuple[dict[str, TableArtifact], list[str]]:
    """Parse `sql_context` into per-table DDL/INSERT artifacts with foreign-key edges."""
    statements = _split_top_level_statements(sql_context)
    tables: dict[str, TableArtifact] = {}
    other_statements: list[str] = []

    for idx, stmt in enumerate(statements):
        create_m = _CREATE_TABLE_RE.match(stmt)
        if create_m:
            raw_name = create_m.group(1)
            low_name = _unquote_identifier(raw_name)
            artifact = TableArtifact(
                name=raw_name.strip('"`[]'),
                name_lower=low_name,
                ddl=stmt.rstrip(";") + ";",
                order_index=idx,
                columns=_extract_columns_from_ddl(stmt),
                foreign_keys={
                    _unquote_identifier(m.group(1))
                    for m in _FK_REF_RE.finditer(stmt)
                    if _unquote_identifier(m.group(1)) != low_name
                },
            )
            tables[low_name] = artifact
            continue

        insert_m = _INSERT_INTO_RE.match(stmt)
        if insert_m:
            low_name = _unquote_identifier(insert_m.group(1))
            if low_name in tables:
                tables[low_name].inserts.append(stmt.rstrip(";") + ";")
                for str_m in _SINGLE_QUOTED_STR_RE.finditer(stmt):
                    val = str_m.group(1).replace("''", "'").strip()
                    if 2 <= len(val) <= 64:
                        tables[low_name].sample_values.add(val.lower())
                continue

        other_statements.append(stmt.rstrip(";") + ";")

    # Enrich columns & FKs directly from SQLite engine if context loads cleanly
    if tables:
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(":memory:")
            conn.executescript(sql_context)
            cur = conn.cursor()
            for low_name, art in tables.items():
                escaped = art.name.replace('"', '""')
                cur.execute(f'PRAGMA table_info("{escaped}")')
                cols = {str(r[1]).lower() for r in cur.fetchall()}
                if cols:
                    art.columns = cols
                cur.execute(f'PRAGMA foreign_key_list("{escaped}")')
                fks = {str(r[2]).lower() for r in cur.fetchall() if str(r[2]).lower() != low_name}
                art.foreign_keys.update(fks)
        except sqlite3.Error:
            pass
        finally:
            if conn is not None:
                conn.close()

    # Infer implicit FK edges from `<other_table>_id` naming conventions when explicit FKs absent
    table_names = set(tables.keys())
    singular_to_table = {_stem_token(t): t for t in table_names}
    for low_name, art in tables.items():
        for col in art.columns:
            if col.endswith("_id") and len(col) > 3:
                prefix = _stem_token(col[:-3])
                target = singular_to_table.get(prefix)
                if target and target != low_name:
                    art.foreign_keys.add(target)

    return tables, other_statements


def link_schema(
    sql_context: str,
    question: str,
    *,
    threshold_tables: int = 8,
    max_tables: int = 8,
    fk_hops: int = 1,
) -> SchemaLinkResult:
    """Prune large multi-table SQLite schemas down to the most relevant tables + FK bridges.

    When a database has `<= threshold_tables` tables, returns the original `sql_context`
    unmodified so small schemas suffer zero recall loss.
    """
    tables, _ = parse_sql_context_tables(sql_context)
    total_tables = len(tables)

    if total_tables == 0 or total_tables <= threshold_tables:
        return SchemaLinkResult(
            pruned_context=sql_context,
            selected_tables=[art.name for art in sorted(tables.values(), key=lambda a: a.order_index)],
            total_tables=total_tables,
            was_pruned=False,
            table_scores={},
            fk_expanded_tables=[],
        )

    q_tokens = set(tokenize_identifier(question))
    q_lower = question.lower()

    # Build inverse document frequency across table + column tokens
    doc_freq: dict[str, int] = defaultdict(int)
    table_name_toks: dict[str, set[str]] = {}
    table_col_toks: dict[str, set[str]] = {}

    for low_name, art in tables.items():
        n_toks = set(tokenize_identifier(art.name))
        c_toks: set[str] = set()
        for col in art.columns:
            c_toks.update(tokenize_identifier(col))
        table_name_toks[low_name] = n_toks
        table_col_toks[low_name] = c_toks
        for tok in n_toks | c_toks:
            doc_freq[tok] += 1

    def _idf(tok: str) -> float:
        df = doc_freq.get(tok, 0)
        return math.log((total_tables + 1.0) / (df + 1.0)) + 1.0

    scores: dict[str, float] = {}
    for low_name, art in tables.items():
        score = 0.0
        # Exact table name substring match bonus
        if low_name in q_lower or _stem_token(low_name) in q_lower:
            score += 4.0
        for tok in q_tokens & table_name_toks[low_name]:
            score += 3.0 * _idf(tok)
        for tok in q_tokens & table_col_toks[low_name]:
            score += 2.0 * _idf(tok)
        # Value-aware linking: check whether literal values from INSERT rows appear in question
        for sample_val in art.sample_values:
            if len(sample_val) >= 3 and re.search(rf"\b{re.escape(sample_val)}\b", q_lower):
                score += 3.5
                break
        scores[low_name] = round(score, 4)

    # Undirected adjacency graph for FK bridge + neighbor expansion
    adj: dict[str, set[str]] = defaultdict(set)
    for src, art in tables.items():
        for dst in art.foreign_keys:
            if dst in tables and dst != src:
                adj[src].add(dst)
                adj[dst].add(src)

    ranked = sorted(
        tables.keys(),
        key=lambda t: (scores[t], -tables[t].order_index),
        reverse=True,
    )

    cap = max(1, min(max_tables, total_tables))
    # Reserve up to 2 slots for FK bridge/neighbor expansion when budget permits
    seed_budget = max(2, cap - 2) if cap >= 4 else cap
    positive_ranked = [t for t in ranked if scores[t] > 0.0]
    selected: list[str] = (positive_ranked or ranked)[:seed_budget]
    selected_set = set(selected)
    fk_expanded: list[str] = []

    # 1. Prioritize bridge tables connecting >= 2 already-selected tables (many-to-many join tables)
    if fk_hops >= 1 and len(selected_set) < cap:
        bridge_candidates: list[tuple[int, float, str]] = []
        for cand in tables:
            if cand in selected_set:
                continue
            connected_selected = len(adj[cand] & selected_set)
            if connected_selected >= 2:
                bridge_candidates.append((connected_selected, scores[cand], cand))
        bridge_candidates.sort(reverse=True)
        for _, _, cand in bridge_candidates:
            if len(selected_set) >= cap:
                break
            selected_set.add(cand)
            selected.append(cand)
            fk_expanded.append(cand)

    # 2. Expand 1-hop FK neighbors of top seed tables until `cap`
    frontier = list(selected)
    for _ in range(max(0, fk_hops)):
        if len(selected_set) >= cap:
            break
        neighbors: list[tuple[float, str]] = []
        seen_n: set[str] = set()
        for node in frontier:
            for nb in adj[node]:
                if nb not in selected_set and nb not in seen_n:
                    seen_n.add(nb)
                    neighbors.append((scores[nb], nb))
        neighbors.sort(key=lambda item: (item[0], -tables[item[1]].order_index), reverse=True)
        next_frontier: list[str] = []
        for _, nb in neighbors:
            if len(selected_set) >= cap:
                break
            selected_set.add(nb)
            selected.append(nb)
            fk_expanded.append(nb)
            next_frontier.append(nb)
        frontier = next_frontier

    # Preserve original DDL declaration order so FK parent tables always precede child tables
    ordered_selected = sorted(selected_set, key=lambda t: tables[t].order_index)
    ddl_parts: list[str] = []
    insert_parts: list[str] = []
    for t in ordered_selected:
        art = tables[t]
        ddl_parts.append(art.ddl)
        insert_parts.extend(art.inserts)

    pruned_context = "\n\n".join(ddl_parts + insert_parts)
    return SchemaLinkResult(
        pruned_context=pruned_context,
        selected_tables=[tables[t].name for t in ordered_selected],
        total_tables=total_tables,
        was_pruned=True,
        table_scores={tables[t].name: scores[t] for t in ordered_selected},
        fk_expanded_tables=[tables[t].name for t in fk_expanded],
    )
