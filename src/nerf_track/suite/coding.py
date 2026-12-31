"""Six sharp algorithmic and systems coding tasks with isolated subprocess harnesses."""

from __future__ import annotations

from nerf_track.suite.models import TaskSpec

CODING_SYSTEM_PROMPT = (
    "You are a precise software engineer. Return only a single Python 3 fenced code block "
    "(```python ... ```) containing the complete requested implementation using only the Python "
    "standard library. Do not include commentary outside the code block."
)

INTERVAL_REF = '''from __future__ import annotations

Interval = tuple[float, bool, float, bool]  # (lo, lo_closed, hi, hi_closed)

def normalize(intervals: list[Interval]) -> list[Interval]:
    valid = [
        (lo, lo_c, hi, hi_c)
        for lo, lo_c, hi, hi_c in intervals
        if lo < hi or (lo == hi and lo_c and hi_c)
    ]
    valid.sort(key=lambda x: (x[0], not x[1], x[2], x[3]))
    out: list[Interval] = []
    for lo, lo_c, hi, hi_c in valid:
        if not out:
            out.append((lo, lo_c, hi, hi_c))
            continue
        plo, plo_c, phi, phi_c = out[-1]
        if lo < phi or (lo == phi and (lo_c or phi_c)):
            if hi > phi or (hi == phi and hi_c and not phi_c):
                out[-1] = (plo, plo_c, hi, hi_c)
        else:
            out.append((lo, lo_c, hi, hi_c))
    return out

def interval_union(a: list[Interval], b: list[Interval]) -> list[Interval]:
    return normalize(list(a) + list(b))

def interval_intersection(a: list[Interval], b: list[Interval]) -> list[Interval]:
    na, nb = normalize(a), normalize(b)
    out: list[Interval] = []
    for lo1, lo1_c, hi1, hi1_c in na:
        for lo2, lo2_c, hi2, hi2_c in nb:
            if lo1 > lo2:
                lo, lo_c = lo1, lo1_c
            elif lo2 > lo1:
                lo, lo_c = lo2, lo2_c
            else:
                lo, lo_c = lo1, (lo1_c and lo2_c)
            if hi1 < hi2:
                hi, hi_c = hi1, hi1_c
            elif hi2 < hi1:
                hi, hi_c = hi2, hi2_c
            else:
                hi, hi_c = hi1, (hi1_c and hi2_c)
            if lo < hi or (lo == hi and lo_c and hi_c):
                out.append((lo, lo_c, hi, hi_c))
    return normalize(out)

def interval_difference(a: list[Interval], b: list[Interval]) -> list[Interval]:
    cur = normalize(a)
    for blo, blo_c, bhi, bhi_c in normalize(b):
        nxt: list[Interval] = []
        for alo, alo_c, ahi, ahi_c in cur:
            disjoint = (bhi < alo or (bhi == alo and not (bhi_c and alo_c))) or (
                blo > ahi or (blo == ahi and not (blo_c and ahi_c))
            )
            if disjoint:
                nxt.append((alo, alo_c, ahi, ahi_c))
                continue
            if alo < blo or (alo == blo and alo_c and not blo_c):
                nxt.append((alo, alo_c, blo, not blo_c))
            if ahi > bhi or (ahi == bhi and ahi_c and not bhi_c):
                nxt.append((bhi, not bhi_c, ahi, ahi_c))
        cur = nxt
    return normalize(cur)
'''

INTERVAL_TESTS = '''
assert interval_union([(0, True, 2, False)], [(2, True, 5, True)]) == [(0, True, 5, True)]
assert interval_union([(0, True, 2, False)], [(2, False, 5, True)]) == [(0, True, 2, False), (2, False, 5, True)]
assert interval_intersection([(1, True, 3, True)], [(3, True, 5, True)]) == [(3, True, 3, True)]
assert interval_intersection([(1, True, 3, False)], [(3, True, 5, True)]) == []
assert interval_difference([(0, True, 10, True)], [(3, True, 3, True)]) == [(0, True, 3, False), (3, False, 10, True)]
assert interval_difference([(0, False, 5, False)], [(0, True, 2, False)]) == [(2, True, 5, False)]
assert interval_difference([(1, True, 2, False), (2, True, 1, True)], [(0, True, 10, True)]) == []
print("PASS:7/7")
'''

TOPO_REF = '''from __future__ import annotations
import heapq

def lex_topo_or_cycle(n: int, edges: list[tuple[int, int]]) -> tuple[str, list[int]]:
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    seen = set()
    for u, v in edges:
        if (u, v) not in seen:
            seen.add((u, v))
            adj[u].append(v)
            indeg[v] += 1
    for u in range(n):
        adj[u].sort()
    heap = [i for i in range(n) if indeg[i] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    if len(order) == n:
        return ("order", order)
    # Find lexicographically smallest elementary cycle starting at its minimum node.
    for start in range(n):
        best: list[int] | None = None
        def dfs(u: int, path: list[int], visited: set[int]) -> None:
            nonlocal best
            if best is not None and path > best[:len(path)]:
                return
            for v in adj[u]:
                if v < start:
                    continue
                if v == start:
                    cand = path[:]
                    if best is None or cand < best:
                        best = cand
                    return
                if v not in visited:
                    visited.add(v)
                    path.append(v)
                    dfs(v, path, visited)
                    path.pop()
                    visited.remove(v)
        dfs(start, [start], {start})
        if best is not None:
            return ("cycle", best)
    raise ValueError("unexpected state")
'''

TOPO_TESTS = '''
assert lex_topo_or_cycle(4, [(3, 1), (2, 1), (1, 0)]) == ("order", [2, 3, 1, 0])
assert lex_topo_or_cycle(3, [(2, 0), (0, 2), (0, 1), (1, 2)]) == ("cycle", [0, 1, 2]) or lex_topo_or_cycle(3, [(2, 0), (0, 2), (0, 1), (1, 2)]) == ("cycle", [0, 2])
assert lex_topo_or_cycle(3, [(2, 0), (0, 2), (0, 1), (1, 2)]) == ("cycle", [0, 1, 2])
assert lex_topo_or_cycle(5, [(0, 1), (1, 2), (2, 3), (3, 1), (3, 4), (4, 1)]) == ("cycle", [1, 2, 3])
assert lex_topo_or_cycle(2, [(1, 1)]) == ("cycle", [1])
assert lex_topo_or_cycle(4, [(2, 0), (2, 0), (3, 1)]) == ("order", [2, 0, 3, 1])
print("PASS:6/6")
'''

PRATT_REF = '''from __future__ import annotations
import re

TOKEN_RE = re.compile(r"\\s*(?:(\\d+(?:\\.\\d+)?)|(\\*\\*|//|<=|>=|==|!=|[+\\-*/%()<>])|([A-Za-z_][A-Za-z0-9_]*))")

def eval_expr(src: str) -> object:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(src):
        m = TOKEN_RE.match(src, pos)
        if not m:
            if src[pos:].strip() == "":
                break
            raise ValueError(f"bad token at {pos}")
        pos = m.end()
        if m.group(1) is not None:
            tokens.append(("NUM", m.group(1)))
        elif m.group(2) is not None:
            tokens.append(("OP", m.group(2)))
        else:
            kw = m.group(3)
            if kw in {"and", "or", "not", "True", "False"}:
                tokens.append(("KW", kw))
            else:
                raise ValueError(f"unknown ident {kw}")
    idx = 0

    def peek() -> tuple[str, str] | None:
        return tokens[idx] if idx < len(tokens) else None

    def consume() -> tuple[str, str]:
        nonlocal idx
        t = tokens[idx]
        idx += 1
        return t

    def parse_or(ev: bool) -> object:
        val = parse_and(ev)
        while peek() == ("KW", "or"):
            consume()
            rhs = parse_and(ev and not bool(val))
            val = val if bool(val) else rhs
        return val

    def parse_and(ev: bool) -> object:
        val = parse_not(ev)
        while peek() == ("KW", "and"):
            consume()
            rhs = parse_not(ev and bool(val))
            val = val if not bool(val) else rhs
        return val

    def parse_not(ev: bool) -> object:
        if peek() == ("KW", "not"):
            consume()
            return not bool(parse_not(ev)) if ev else False
        return parse_cmp(ev)

    def parse_cmp(ev: bool) -> object:
        left = parse_add(ev)
        while peek() and peek()[0] == "OP" and peek()[1] in {"<", "<=", ">", ">=", "==", "!="}:
            op = consume()[1]
            right = parse_add(ev)
            if ev:
                if op == "<": left = left < right
                elif op == "<=": left = left <= right
                elif op == ">": left = left > right
                elif op == ">=": left = left >= right
                elif op == "==": left = left == right
                elif op == "!=": left = left != right
        return left

    def parse_add(ev: bool) -> object:
        val = parse_mul(ev)
        while peek() and peek()[0] == "OP" and peek()[1] in {"+", "-"}:
            op = consume()[1]
            rhs = parse_mul(ev)
            if ev:
                val = (val + rhs) if op == "+" else (val - rhs)
        return val

    def parse_mul(ev: bool) -> object:
        val = parse_unary(ev)
        while peek() and peek()[0] == "OP" and peek()[1] in {"*", "/", "//", "%"}:
            op = consume()[1]
            rhs = parse_unary(ev)
            if ev:
                if op == "*": val = val * rhs
                elif op == "/": val = val / rhs
                elif op == "//": val = val // rhs
                elif op == "%": val = val % rhs
        return val

    def parse_unary(ev: bool) -> object:
        if peek() and peek()[0] == "OP" and peek()[1] in {"+", "-"}:
            op = consume()[1]
            v = parse_unary(ev)
            return (-v if op == "-" else +v) if ev else 0
        return parse_pow(ev)

    def parse_pow(ev: bool) -> object:
        base = parse_atom(ev)
        if peek() == ("OP", "**"):
            consume()
            exp = parse_unary(ev)
            return (base ** exp) if ev else 0
        return base

    def parse_atom(ev: bool) -> object:
        tok = consume()
        if tok[0] == "NUM":
            return float(tok[1]) if "." in tok[1] else int(tok[1])
        if tok == ("KW", "True"):
            return True
        if tok == ("KW", "False"):
            return False
        if tok == ("OP", "("):
            v = parse_or(ev)
            end = consume()
            if end != ("OP", ")"):
                raise ValueError("missing )")
            return v
        raise ValueError(f"unexpected {tok}")

    result = parse_or(True)
    if idx != len(tokens):
        raise ValueError("trailing tokens")
    return result
'''

PRATT_TESTS = '''
assert eval_expr("2 ** 3 ** 2") == 512
assert eval_expr("-2 ** 2") == -4
assert eval_expr("(-2) ** 2") == 4
assert eval_expr("False and (1 / 0 == 0)") is False
assert eval_expr("True or (1 / 0 == 0)") is True
try:
    eval_expr("True and (1 / 0 == 0)")
    raise AssertionError("expected ZeroDivisionError")
except ZeroDivisionError:
    pass
assert eval_expr("not (3 >= 4) and (17 // 5 == 3) and (17 % 5 == 2)") is True
print("PASS:7/7")
'''

LRU_REF = '''from __future__ import annotations
from collections import OrderedDict
from typing import Callable, Any

class TTLLRUCache:
    def __init__(self, capacity: int, clock: Callable[[], float]) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self.clock = clock
        self._data: OrderedDict[Any, tuple[Any, float]] = OrderedDict()

    def _purge_expired(self) -> None:
        now = self.clock()
        expired = [k for k, (_, exp) in self._data.items() if now >= exp]
        for k in expired:
            del self._data[k]

    def put(self, key: Any, value: Any, ttl: float) -> None:
        self._purge_expired()
        now = self.clock()
        if ttl <= 0:
            self._data.pop(key, None)
            return
        if key in self._data:
            self._data.move_to_end(key)
        elif len(self._data) >= self.capacity:
            self._data.popitem(last=False)
        self._data[key] = (value, now + ttl)

    def get(self, key: Any, default: Any = None) -> Any:
        self._purge_expired()
        item = self._data.get(key)
        if item is None:
            return default
        self._data.move_to_end(key)
        return item[0]

    def peek(self, key: Any, default: Any = None) -> Any:
        self._purge_expired()
        item = self._data.get(key)
        return default if item is None else item[0]

    def size(self) -> int:
        self._purge_expired()
        return len(self._data)
'''

LRU_TESTS = '''
t = [0.0]
c = TTLLRUCache(2, lambda: t[0])
c.put("a", 1, 5.0)
c.put("b", 2, 10.0)
assert c.peek("a") == 1  # peek does not refresh LRU
t[0] = 2.0
c.put("c", 3, 10.0)  # evicts "a", not "b"
assert c.get("a") is None
assert c.get("b") == 2
assert c.size() == 2
t[0] = 10.0  # "b" expires at 10.0, before eviction
c.put("d", 4, 10.0)  # should purge "b", NOT evict "c"
assert c.get("c") == 3
assert c.get("d") == 4
assert c.get("b") is None
c.put("e", 5, 0.0)
assert c.size() == 2
print("PASS:7/7")
'''

CRON_REF = '''from __future__ import annotations
from datetime import datetime, timedelta, timezone

def _parse_field(expr: str, lo: int, hi: int, is_dow: bool = False) -> tuple[bool, set[int]]:
    is_star = expr.strip() == "*"
    vals: set[int] = set()
    for part in expr.split(","):
        part = part.strip()
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
        else:
            base, step = part, 1
        if base == "*":
            a, b = lo, hi
        elif "-" in base:
            a_s, b_s = base.split("-", 1)
            a, b = int(a_s), int(b_s)
        else:
            a = b = int(base)
        for v in range(a, b + 1, step):
            if is_dow and v == 7:
                vals.add(0)
            else:
                vals.add(v)
    return is_star, vals

def next_cron_utc(expr: str, after: datetime) -> datetime:
    fields = expr.strip().split()
    if len(fields) != 5:
        raise ValueError("expected 5 fields")
    _, mins = _parse_field(fields[0], 0, 59)
    _, hrs = _parse_field(fields[1], 0, 23)
    dom_star, doms = _parse_field(fields[2], 1, 31)
    _, mons = _parse_field(fields[3], 1, 12)
    dow_star, dows = _parse_field(fields[4], 0, 6, is_dow=True)
    dt = after.astimezone(timezone.utc).replace(second=0, microsecond=0) + timedelta(minutes=1)
    limit = dt + timedelta(days=366 * 8)
    while dt <= limit:
        if dt.month not in mons:
            if dt.month == 12:
                dt = dt.replace(year=dt.year + 1, month=1, day=1, hour=0, minute=0)
            else:
                dt = dt.replace(month=dt.month + 1, day=1, hour=0, minute=0)
            continue
        cron_dow = (dt.weekday() + 1) % 7  # Sunday=0 .. Saturday=6
        dom_ok = dt.day in doms
        dow_ok = cron_dow in dows
        if dom_star and dow_star:
            day_ok = True
        elif dom_star:
            day_ok = dow_ok
        elif dow_star:
            day_ok = dom_ok
        else:
            day_ok = dom_ok or dow_ok
        if not day_ok:
            dt = (dt + timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if dt.hour not in hrs:
            dt = (dt + timedelta(hours=1)).replace(minute=0)
            continue
        if dt.minute not in mins:
            dt = dt + timedelta(minutes=1)
            continue
        return dt
    raise ValueError("no match found")
'''

CRON_TESTS = '''
from datetime import datetime, timezone
UTC = timezone.utc
assert next_cron_utc("*/15 9-17 * * 1-5", datetime(2026, 12, 25, 17, 45, tzinfo=UTC)) == datetime(2026, 12, 28, 9, 0, tzinfo=UTC)
assert next_cron_utc("0 0 29 2 *", datetime(2025, 3, 1, 0, 0, tzinfo=UTC)) == datetime(2028, 2, 29, 0, 0, tzinfo=UTC)
# Standard cron OR semantics between DOM and DOW when neither is '*'
assert next_cron_utc("30 12 13 * 5", datetime(2026, 11, 1, 0, 0, tzinfo=UTC)) == datetime(2026, 11, 6, 12, 30, tzinfo=UTC)
assert next_cron_utc("0 8 * * 7", datetime(2026, 12, 28, 0, 0, tzinfo=UTC)) == datetime(2027, 1, 3, 8, 0, tzinfo=UTC)
print("PASS:4/4")
'''

NFA_REF = '''from __future__ import annotations

def _parse_class(pat: str, i: int) -> tuple[tuple[str, object], int]:
    i += 1
    neg = False
    if i < len(pat) and pat[i] == "^":
        neg = True
        i += 1
    chars: set[str] = set()
    while i < len(pat) and pat[i] != "]":
        if i + 2 < len(pat) and pat[i + 1] == "-" and pat[i + 2] != "]":
            for c in range(ord(pat[i]), ord(pat[i + 2]) + 1):
                chars.add(chr(c))
            i += 3
        else:
            chars.add(pat[i])
            i += 1
    if i >= len(pat):
        raise ValueError("unclosed class")
    return ("CLS", (neg, frozenset(chars))), i + 1

def _to_postfix(pat: str) -> list[tuple[str, object]]:
    # Tokenize into atoms, operators, parens, with explicit concat '.'
    raw: list[tuple[str, object]] = []
    i = 0
    while i < len(pat):
        ch = pat[i]
        if ch == "[":
            tok, i = _parse_class(pat, i)
            raw.append(tok)
        elif ch == ".":
            raw.append(("ANY", None))
            i += 1
        elif ch in "()*+?|":
            raw.append(("OP", ch))
            i += 1
        else:
            raw.append(("LIT", ch))
            i += 1
    def is_atom_end(t: tuple[str, object]) -> bool:
        return t[0] in {"LIT", "ANY", "CLS"} or t in {("OP", ")"), ("OP", "*"), ("OP", "+"), ("OP", "?")}
    def is_atom_start(t: tuple[str, object]) -> bool:
        return t[0] in {"LIT", "ANY", "CLS"} or t == ("OP", "(")
    tokens: list[tuple[str, object]] = []
    for t in raw:
        if tokens and is_atom_end(tokens[-1]) and is_atom_start(t):
            tokens.append(("OP", "CAT"))
        tokens.append(t)
    prec = {"|": 1, "CAT": 2, "*": 3, "+": 3, "?": 3}
    out: list[tuple[str, object]] = []
    ops: list[tuple[str, object]] = []
    for t in tokens:
        if t[0] != "OP":
            out.append(t)
        elif t[1] == "(":
            ops.append(t)
        elif t[1] == ")":
            while ops and ops[-1][1] != "(":
                out.append(ops.pop())
            ops.pop()
        else:
            while ops and ops[-1][1] != "(" and prec[str(ops[-1][1])] >= prec[str(t[1])]:
                out.append(ops.pop())
            ops.append(t)
    while ops:
        out.append(ops.pop())
    return out

def nfa_fullmatch(pattern: str, text: str) -> bool:
    # Build epsilon-NFA using adjacency list
    trans: list[list[tuple[object, int]]] = []
    def new_state() -> int:
        trans.append([])
        return len(trans) - 1
    stack: list[tuple[int, int]] = []
    for kind, val in _to_postfix(pattern):
        if kind in {"LIT", "ANY", "CLS"}:
            s, e = new_state(), new_state()
            trans[s].append(((kind, val), e))
            stack.append((s, e))
        elif val == "CAT":
            s2, e2 = stack.pop()
            s1, e1 = stack.pop()
            trans[e1].append(("EPS", s2))
            stack.append((s1, e2))
        elif val == "|":
            s2, e2 = stack.pop()
            s1, e1 = stack.pop()
            s, e = new_state(), new_state()
            trans[s].extend([("EPS", s1), ("EPS", s2)])
            trans[e1].append(("EPS", e))
            trans[e2].append(("EPS", e))
            stack.append((s, e))
        elif val == "*":
            s1, e1 = stack.pop()
            s, e = new_state(), new_state()
            trans[s].extend([("EPS", s1), ("EPS", e)])
            trans[e1].extend([("EPS", s1), ("EPS", e)])
            stack.append((s, e))
        elif val == "+":
            s1, e1 = stack.pop()
            s, e = new_state(), new_state()
            trans[s].append(("EPS", s1))
            trans[e1].extend([("EPS", s1), ("EPS", e)])
            stack.append((s, e))
        elif val == "?":
            s1, e1 = stack.pop()
            s, e = new_state(), new_state()
            trans[s].extend([("EPS", s1), ("EPS", e)])
            trans[e1].append(("EPS", e))
            stack.append((s, e))
    start, accept = stack.pop() if stack else (new_state(), 0)
    if not trans:
        return text == ""
    def closure(states: set[int]) -> set[int]:
        stk = list(states)
        res = set(states)
        while stk:
            u = stk.pop()
            for lbl, v in trans[u]:
                if lbl == "EPS" and v not in res:
                    res.add(v)
                    stk.append(v)
        return res
    cur = closure({start})
    for ch in text:
        nxt: set[int] = set()
        for u in cur:
            for lbl, v in trans[u]:
                if lbl == "EPS":
                    continue
                kind, val = lbl  # type: ignore[misc]
                if kind == "ANY" or (kind == "LIT" and ch == val):
                    nxt.add(v)
                elif kind == "CLS":
                    neg, chars = val  # type: ignore[misc]
                    if (ch in chars) != neg:
                        nxt.add(v)
        cur = closure(nxt)
        if not cur:
            return False
    return accept in cur
'''

NFA_TESTS = '''
assert nfa_fullmatch("a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?a?" + "a"*25, "a"*25) is True
assert nfa_fullmatch("(ab|cd)+[0-9]{0}", "") is False
assert nfa_fullmatch("(ab|cd)+[0-9]+", "ababcd42") is True
assert nfa_fullmatch("[^0-9]+[a-z]?", "hello9") is False
assert nfa_fullmatch("[^0-9]+", "hello!") is True
assert nfa_fullmatch("a.c|x*y", "axc") is True
assert nfa_fullmatch("a.c|x*y", "y") is True
print("PASS:6/6")
'''

CODING_TASKS: tuple[TaskSpec, ...] = (
    TaskSpec(
        task_id="code_interval_algebra",
        suite="coding",
        title="Open/Closed Interval Algebra",
        prompt=(
            "Implement `normalize(intervals)`, `interval_union(a, b)`, "
            "`interval_intersection(a, b)`, and `interval_difference(a, b)` where each interval "
            "is `(lo, lo_closed, hi, hi_closed)` (float, bool, float, bool). "
            "Drop empty intervals (including `(x, False, x, False)` and `(x, True, x, False)`), "
            "keep point intervals `(x, True, x, True)`, and merge touching intervals iff at least "
            "one endpoint at the boundary is closed."
        ),
        system_prompt=CODING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="python_unittest",
        grader_config={"test_code": INTERVAL_TESTS, "timeout": 10},
        reference_solution=INTERVAL_REF,
        profiles=("daily", "full"),
    ),
    TaskSpec(
        task_id="code_lex_toposort_cycle",
        suite="coding",
        title="Lexicographically Smallest Toposort or Cycle",
        prompt=(
            "Implement `lex_topo_or_cycle(n: int, edges: list[tuple[int, int]]) -> tuple[str, list[int]]` "
            "for a directed graph with nodes `0..n-1` (may contain duplicate edges or self-loops). "
            "If acyclic, return `('order', order)` with the lexicographically smallest topological ordering. "
            "If cyclic, return `('cycle', cycle)` with the lexicographically smallest elementary directed "
            "cycle starting at its minimum node."
        ),
        system_prompt=CODING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="python_unittest",
        grader_config={"test_code": TOPO_TESTS, "timeout": 10},
        reference_solution=TOPO_REF,
        profiles=("daily", "full"),
    ),
    TaskSpec(
        task_id="code_pratt_expr",
        suite="coding",
        title="Short-Circuiting Expression Evaluator",
        prompt=(
            "Implement `eval_expr(src: str)` supporting integer/float literals, `True`/`False`, "
            "parentheses, right-associative `**`, unary `+/-` (binding tighter than `**`? No — "
            "match Python: `-2 ** 2 == -4`), `* / // %`, `+ -`, `< <= > >= == !=`, and short-circuit "
            "`not`, `and`, `or`. Raise `ZeroDivisionError` ONLY when dividing on an evaluated branch "
            "(e.g., `False and (1 / 0 == 0)` must return `False`)."
        ),
        system_prompt=CODING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="python_unittest",
        grader_config={"test_code": PRATT_TESTS, "timeout": 10},
        reference_solution=PRATT_REF,
        profiles=("daily", "full"),
    ),
    TaskSpec(
        task_id="code_lru_ttl",
        suite="coding",
        title="LRU Cache with TTL & Monotonic Clock",
        prompt=(
            "Implement `TTLLRUCache(capacity: int, clock: Callable[[], float])` with methods "
            "`put(key, value, ttl)`, `get(key, default=None)`, `peek(key, default=None)`, and `size()`. "
            "Entries expire when `clock() >= inserted_at + ttl`. Always purge expired entries BEFORE "
            "evicting LRU entries. `peek` must NOT refresh LRU order. `put` with `ttl <= 0` removes "
            "the key if present and does not insert."
        ),
        system_prompt=CODING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="python_unittest",
        grader_config={"test_code": LRU_TESTS, "timeout": 10},
        reference_solution=LRU_REF,
        profiles=("solo_lean", "quick", "daily", "full"),
    ),
    TaskSpec(
        task_id="code_cron_next",
        suite="coding",
        title="5-Field UTC Cron Next Trigger",
        prompt=(
            "Implement `next_cron_utc(expr: str, after: datetime) -> datetime` returning the strictly "
            "next matching UTC datetime (seconds=0, microseconds=0) for a standard 5-field cron "
            "expression (`min hour dom month dow`). Support `*`, ranges `a-b`, steps `*/k` or `a-b/k`, "
            "comma lists, `dow=7` as Sunday (`0`), leap years, and standard cron OR semantics when "
            "both DOM and DOW are restricted (neither is `*`)."
        ),
        system_prompt=CODING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="python_unittest",
        grader_config={"test_code": CRON_TESTS, "timeout": 10},
        reference_solution=CRON_REF,
        profiles=("daily", "full"),
    ),
    TaskSpec(
        task_id="code_nfa_regex",
        suite="coding",
        title="Linear-Time Thompson NFA Regex",
        prompt=(
            "Implement `nfa_fullmatch(pattern: str, text: str) -> bool` using a linear-time "
            "Thompson NFA simulation (must NOT suffer exponential backtracking on `a?^25 a^25`). "
            "Support literals, `.`, `*`, `+`, `?`, `|`, `(...)`, `[a-z]` character classes, and "
            "`[^...]` negated classes."
        ),
        system_prompt=CODING_SYSTEM_PROMPT,
        timeout_seconds=60,
        grader_type="python_unittest",
        grader_config={"test_code": NFA_TESTS, "timeout": 10},
        reference_solution=NFA_REF,
        profiles=("daily", "full"),
    ),
)
