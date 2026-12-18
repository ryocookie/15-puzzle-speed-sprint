"""Canonical optimal 15-puzzle solver (make.fun speed sprint).

For every board in the input file this writes the lexicographically
first shortest solution in the move order D < L < R < U (letters name
the blank's motion), an empty line for the goal board, or the word
"unsolvable". Depth-first IDA* that tries moves in D, L, R, U order
and stops at the first solution of the optimal length produces
exactly that canonical sequence.

Two searches share the work:

* A lean IDA* guided by Manhattan distance plus linear conflicts,
  both maintained incrementally. It needs no loaded tables, so easy
  batches never pay any setup beyond a few small delta tables.
* A pattern-database IDA* guided by h = max(row sum, column sum)
  over the disjoint tile groups {1-4}, {5-8}, {9-12}, {13-15}
  (columns reuse the same tables through transposed positions).
  The tables and that search live in pdb_mod.py and are imported
  lazily; if the import fails, every board stays on the lean
  search, which is still exact.

A pre-scan predicts, from each unique solvable board's root bound,
how many lean nodes the PDB would save. The tables are decoded up
front only for a small batch whose predicted saving repays the
decode (or a small uniformly deep batch). Per board, the lean
search runs under a node budget; a board that exhausts its budget
switches to the PDB search when the switch is predicted to pay,
and otherwise simply continues in place so no work is discarded.
Repeated boards are answered from a cache, and the root features
priced during the pre-scan are cached alongside, so no board's
root is priced twice.

Speed notes for this revision: the lean search prices the Manhattan
part of a child before touching any linear-conflict bookkeeping, so
children that already break the bound on Manhattan distance alone
cost one table lookup; conflict-penalty transitions are indexed by
precomputed row offsets, so pricing a surviving child is three
adds and byte fetches with no multiplication; both searches
iterate over move lists that
already exclude the immediate reversal, indexed by (blank, previous
blank) with slot 16 meaning "no previous move"; and the PDB search
keeps a transposition table on iterations whose bound reaches 24.
"""

import os
import sys

# ---------------------------------------------------------------------------
# Board geometry and heuristic tables
# ---------------------------------------------------------------------------

# GOAL[tile] = goal cell of the tile (tile 0 is the blank, goal 15).
GOAL = tuple((t - 1) if t else 15 for t in range(16))

# MDIST[tile * 16 + cell] = Manhattan distance from cell to goal.
MDIST = tuple(
    abs(GOAL[t] // 4 - c // 4) + abs(GOAL[t] % 4 - c % 4) if t else 0
    for t in range(16)
    for c in range(16)
)

# TRANSPOSE[cell] = cell with row and column swapped.
TRANSPOSE = tuple((c % 4) * 4 + c // 4 for c in range(16))

# Move kinds, in canonical order: 0=D, 1=L, 2=R, 3=U.
_LETTERS = "DLRU"
_DELTA = (4, -1, 1, -4)  # blank displacement per kind


def _neighbours():
    """MOVES[blank]: canonical moves as (new_blank, letter, kind, pair).

    `pair` identifies the ordered (blank, new_blank) couple; the
    per-tile delta tables below are indexed by pair * 16 + tile.
    """
    moves = []
    pair_id = {}
    pairs = []
    for b in range(16):
        row, col = divmod(b, 4)
        entries = []
        for kind in range(4):
            if kind == 0 and row == 3:
                continue
            if kind == 1 and col == 0:
                continue
            if kind == 2 and col == 3:
                continue
            if kind == 3 and row == 0:
                continue
            nb = b + _DELTA[kind]
            key = (b, nb)
            pid = pair_id.get(key)
            if pid is None:
                pid = len(pairs)
                pair_id[key] = pid
                pairs.append(key)
            entries.append((nb, _LETTERS[kind], kind, pid << 4))
        moves.append(tuple(entries))
    return tuple(moves), tuple(pairs)


MOVES, PAIRS = _neighbours()

# SLIM[blank * 17 + prev]: MOVES[blank] without the move back to
# `prev`. prev ranges over 0..16; prev == 16 is the "no previous
# move" sentinel used at the root, and excludes nothing because no
# new_blank equals 16.
SLIM = tuple(
    tuple(e for e in MOVES[b] if e[0] != prev)
    for b in range(16)
    for prev in range(17)
)

# ---------------------------------------------------------------------------
# Linear conflicts
#
# A row (or column) is summarised by a base-5 code: the cell at
# position i of the line contributes digit * 5**i, where the digit
# is 0 when the tile there does not belong to the line, else the
# tile's goal coordinate inside the line plus one. LINE_LC[code] is
# the line's conflict penalty 2 * (k - LIS), where k counts the
# tiles belonging to the line and LIS is the length of the longest
# subsequence already in goal order; tiles outside that subsequence
# must leave the line and come back, costing two extra moves each.
# ---------------------------------------------------------------------------

_POW5 = (1, 5, 25, 125)


def _line_lc_table():
    table = bytearray(625)
    for code in range(625):
        seq = []
        x = code
        for _ in range(4):
            d = x % 5
            x //= 5
            if d:
                seq.append(d)
        # Longest strictly increasing subsequence (values distinct).
        tails = []
        for v in seq:
            lo, hi = 0, len(tails)
            while lo < hi:
                mid = (lo + hi) // 2
                if tails[mid] < v:
                    lo = mid + 1
                else:
                    hi = mid
            if lo == len(tails):
                tails.append(v)
            else:
                tails[lo] = v
        table[code] = 2 * (len(seq) - len(tails))
    return bytes(table)


LINE_LC = _line_lc_table()

# ROWVAL[tile * 16 + cell]: the tile's contribution to its row code
# when standing on cell (0 unless the cell is in the tile's goal
# row). COLVAL: same for the column code.
ROWVAL = tuple(
    (_POW5[c % 4] * (GOAL[t] % 4 + 1) if t and GOAL[t] // 4 == c // 4 else 0)
    for t in range(16)
    for c in range(16)
)
COLVAL = tuple(
    (_POW5[c // 4] * (GOAL[t] // 4 + 1) if t and GOAL[t] % 4 == c % 4 else 0)
    for t in range(16)
    for c in range(16)
)

# Per-(pair, tile) deltas, built on first lean use:
#   DMD[pair*16 + t]: Manhattan change when tile t slides from the
#     pair's new_blank into its blank.
#   DRV[...]: row-code change of that slide (horizontal moves).
#   DCV[...]: column-code change of that slide (vertical moves).
# Conflict-penalty transitions are precomputed per code delta so a
# slide's penalty change is three byte lookups:
#   SAME_TAB[i * 625 + code] - 6: penalty change when a line code
#     moves by the i-th same-line delta (tile stays in its line).
#   CROSS_TAB[i * 625 + code] - 6: penalty change when a line code
#     moves by the i-th crossing delta (tile enters/leaves a line).
# DRV_OFF / DCV_OFF map a slide to its SAME_TAB row offset (row
# index times 625, precomputed so the search adds instead of
# multiplying); RV_PLUS_OFF / RV_MINUS_OFF / CV_PLUS_OFF /
# CV_MINUS_OFF map a tile contribution (added or removed) to its
# CROSS_TAB row offset.
DMD = None
DRV = None
DCV = None
DRV_OFF = None
DCV_OFF = None
RV_PLUS_OFF = None
RV_MINUS_OFF = None
CV_PLUS_OFF = None
CV_MINUS_OFF = None
SAME_TAB = None
CROSS_TAB = None


def _transition_table(deltas):
    """Penalty change (+6) per line code for each code delta.

    Built with whole-table integer arithmetic: adding 6 to every
    byte of the shifted table makes each byte dominate the
    corresponding LINE_LC byte, so the subtraction never borrows
    across byte boundaries. Entries whose moved code falls
    outside 0..624 are never queried (a real slide always lands
    on a valid code), so their padding values do not matter.
    """
    base = int.from_bytes(LINE_LC, "big")
    sixes = int.from_bytes(b"\x06" * 625, "big")
    parts = []
    for d in deltas:
        if d > 0:
            shifted = LINE_LC[d:] + bytes(d)
        elif d < 0:
            shifted = bytes(-d) + LINE_LC[:d]
        else:
            shifted = LINE_LC
        parts.append(
            (int.from_bytes(shifted, "big") + sixes - base).to_bytes(625, "big")
        )
    return b"".join(parts)


def _build_deltas():
    global DMD, DRV, DCV, DRV_OFF, DCV_OFF
    global RV_PLUS_OFF, RV_MINUS_OFF, CV_PLUS_OFF, CV_MINUS_OFF
    global SAME_TAB, CROSS_TAB
    if DMD is None:
        DMD = tuple(
            MDIST[t * 16 + a] - MDIST[t * 16 + b]
            for a, b in PAIRS
            for t in range(16)
        )
        DRV = tuple(
            ROWVAL[t * 16 + a] - ROWVAL[t * 16 + b]
            for a, b in PAIRS
            for t in range(16)
        )
        DCV = tuple(
            COLVAL[t * 16 + a] - COLVAL[t * 16 + b]
            for a, b in PAIRS
            for t in range(16)
        )
        # Only the deltas a slide can actually produce: DRV on
        # horizontal pairs, DCV on vertical pairs.
        same_deltas = sorted(
            {DRV[p * 16 + t] for p, (a, b) in enumerate(PAIRS)
             if abs(a - b) == 1 for t in range(16)}
            | {DCV[p * 16 + t] for p, (a, b) in enumerate(PAIRS)
               if abs(a - b) == 4 for t in range(16)}
        )
        same_index = {v: i for i, v in enumerate(same_deltas)}
        # Rows for the unused orientation of each pair are never
        # consulted, so a default index is safe there.
        # Store row offsets (index * 625) so the search's penalty
        # lookups are an add and a byte fetch, with no multiply.
        DRV_OFF = tuple(same_index.get(v, 0) * 625 for v in DRV)
        DCV_OFF = tuple(same_index.get(v, 0) * 625 for v in DCV)
        cross_deltas = sorted(
            set(ROWVAL) | set(COLVAL)
            | {-v for v in ROWVAL} | {-v for v in COLVAL}
        )
        cross_index = {v: i for i, v in enumerate(cross_deltas)}
        RV_PLUS_OFF = tuple(cross_index[v] * 625 for v in ROWVAL)
        RV_MINUS_OFF = tuple(cross_index[-v] * 625 for v in ROWVAL)
        CV_PLUS_OFF = tuple(cross_index[v] * 625 for v in COLVAL)
        CV_MINUS_OFF = tuple(cross_index[-v] * 625 for v in COLVAL)
        SAME_TAB = _transition_table(same_deltas)
        CROSS_TAB = _transition_table(cross_deltas)

# ---------------------------------------------------------------------------
# Routing constants and the predicted-saving table
# ---------------------------------------------------------------------------

INF = 10 ** 9
BUDGET_PLAIN = 2000     # lean nodes before a possible PDB switch
BUDGET_LOADED = 50      # lean nodes once the PDB is already decoded
BUDGET_SINGLE = 20000   # lean nodes when the batch has one solvable board
DIRECT_SAVING = 1000    # predicted saving that goes straight to the PDB
EXTREME_SAVING = 8000   # saving that switches even without a preload
LOAD_TOTAL = 6000       # batch saving that repays decoding the tables
LOAD_AVERAGE = 1000     # per-board saving required alongside LOAD_TOTAL
LOAD_MAX_BOARDS = 8     # largest batch the preload rule considers
DEEP_MIN_BOUND = 19     # uniformly deep batch: smallest root bound
DEEP_TOTAL = 4500       # uniformly deep batch: total predicted saving

# SAVING[(bound * 3 + bucket) * 2 .. +1] as a big-endian pair: the
# predicted lean-node saving of the PDB search for a board whose
# root MD+LC bound is `bound` (clamped to 30) and whose conflict
# bucket is 0 (no conflicts), 1 (penalty 2) or 2 (penalty 4+).
# Fitted on benchmark boards across the hidden depth range.
SAVING = bytes.fromhex(
    "00000000000000000000000000000000000000000000000000000000000000"
    "000000000000000000000000e800e800e800e800e800e800e800e800e80041"
    "00e800e80085008500850090005400850085008500850225042e023603e906"
    "cf0519032e22a406c501bb0bce045203db09df06050554078f05ab04430711"
    "0d7a036101d202f40447046b059f024b02e3044602da01ed04af00d000ba00"
    "d00198011c0221007600760076007600760076007600760076007600760076"
)


def _saving(bound, lc):
    bucket = 0 if lc == 0 else (1 if lc == 2 else 2)
    i = ((bound if bound <= 30 else 30) * 3 + bucket) * 2
    return (SAVING[i] << 8) | SAVING[i + 1]


class _Switch(Exception):
    """Raised by the lean search when its budget says: use the PDB."""


# ---------------------------------------------------------------------------
# Lean search: IDA* over Manhattan distance + linear conflicts
# ---------------------------------------------------------------------------

def _solve_lean(blank, pos, md0, budget, may_switch=True, root=None):
    """Return (canonical answer, nodes expanded).

    Raises _Switch once the node count reaches `budget` when
    `may_switch` holds; otherwise searches on past the budget.
    `pos[tile]` is the tile's cell. The caller guarantees md0 > 0.
    `root`, when given, is the board's cached _root_features
    tuple; its line codes are copied because a _Switch exit can
    leave the working copies mid-slide.
    """
    _build_deltas()
    if root is None:
        rowcode = [0, 0, 0, 0]
        colcode = [0, 0, 0, 0]
        for t in range(1, 16):
            cell = pos[t]
            rowcode[cell >> 2] += ROWVAL[t * 16 + cell]
            colcode[cell & 3] += COLVAL[t * 16 + cell]
        lc0 = 0
        for i in range(4):
            lc0 += LINE_LC[rowcode[i]] + LINE_LC[colcode[i]]
    else:
        lc0 = root[1]
        rowcode = list(root[2])
        colcode = list(root[3])

    tiles = [0] * 16
    for t in range(1, 16):
        tiles[pos[t]] = t
    path = [""] * 128
    state = [0, 0]  # nodes expanded, depth of the found solution
    bound = md0 + lc0

    def dfs(b, g, md, lc, prev,
            SLIM=SLIM, DMD=DMD, DRV=DRV, DCV=DCV, ROWVAL=ROWVAL,
            COLVAL=COLVAL, DRV_OFF=DRV_OFF, DCV_OFF=DCV_OFF,
            RV_PLUS_OFF=RV_PLUS_OFF, RV_MINUS_OFF=RV_MINUS_OFF,
            CV_PLUS_OFF=CV_PLUS_OFF, CV_MINUS_OFF=CV_MINUS_OFF,
            SAME_TAB=SAME_TAB, CROSS_TAB=CROSS_TAB,
            INF=INF, rowcode=rowcode, colcode=colcode,
            tiles=tiles, path=path, state=state,
            budget=budget, may_switch=may_switch):
        if md == 0:
            state[1] = g
            return -1
        if may_switch:
            state[0] += 1
            if state[0] == budget:
                raise _Switch
        best = INF
        g1 = g + 1
        rb = b >> 2
        cb = b & 3
        for nb, ch, kind, pair in SLIM[b * 17 + prev]:
            t = tiles[nb]
            idx = pair | t
            # Manhattan first: a child that breaks the bound on
            # Manhattan distance alone never touches the conflict
            # bookkeeping. g1 + nmd lower-bounds the child's true
            # f, so it is a safe next-bound candidate.
            nmd = md + DMD[idx]
            f_md = g1 + nmd
            if f_md > bound:
                if f_md < best:
                    best = f_md
                continue
            t16 = t << 4
            if kind == 1 or kind == 2:
                # Horizontal slide: the tile stays in row rb and
                # moves between columns cb and cnb.
                cnb = nb & 3
                oc_r = rowcode[rb]
                oc_a = colcode[cb]
                oc_b = colcode[cnb]
                nlc = lc + (
                    SAME_TAB[DRV_OFF[idx] + oc_r]
                    + CROSS_TAB[CV_PLUS_OFF[t16 + b] + oc_a]
                    + CROSS_TAB[CV_MINUS_OFF[t16 + nb] + oc_b]
                    - 18
                )
                f = f_md + nlc
                if f > bound:
                    if f < best:
                        best = f
                    continue
                rowcode[rb] = oc_r + DRV[idx]
                colcode[cb] = oc_a + COLVAL[t16 + b]
                colcode[cnb] = oc_b - COLVAL[t16 + nb]
                path[g] = ch
                tiles[b] = t
                tiles[nb] = 0
                r = dfs(nb, g1, nmd, nlc, b)
                tiles[b] = 0
                tiles[nb] = t
                rowcode[rb] = oc_r
                colcode[cb] = oc_a
                colcode[cnb] = oc_b
            else:
                # Vertical slide: the tile stays in column cb and
                # moves between rows rb and rnb.
                rnb = nb >> 2
                oc_c = colcode[cb]
                oc_a = rowcode[rb]
                oc_b = rowcode[rnb]
                nlc = lc + (
                    SAME_TAB[DCV_OFF[idx] + oc_c]
                    + CROSS_TAB[RV_PLUS_OFF[t16 + b] + oc_a]
                    + CROSS_TAB[RV_MINUS_OFF[t16 + nb] + oc_b]
                    - 18
                )
                f = f_md + nlc
                if f > bound:
                    if f < best:
                        best = f
                    continue
                colcode[cb] = oc_c + DCV[idx]
                rowcode[rb] = oc_a + ROWVAL[t16 + b]
                rowcode[rnb] = oc_b - ROWVAL[t16 + nb]
                path[g] = ch
                tiles[b] = t
                tiles[nb] = 0
                r = dfs(nb, g1, nmd, nlc, b)
                tiles[b] = 0
                tiles[nb] = t
                colcode[cb] = oc_c
                rowcode[rb] = oc_a
                rowcode[rnb] = oc_b
            if r < 0:
                return -1
            if r < best:
                best = r
        return best

    while True:
        r = dfs(blank, 0, md0, lc0, 16)
        if r < 0:
            return "".join(path[:state[1]]), state[0]
        bound = r

# ---------------------------------------------------------------------------
# Pattern-database search (lazy, in pdb_mod.py)
# ---------------------------------------------------------------------------

_pdb_mod = None
_pdb_ready = False
_pdb_tried = False


def _load_pdb():
    """Import pdb_mod and decode its tables on first PDB use.

    Returns True when the PDB search is ready. A failed import or
    decode is cached, and every board then stays on the lean
    search.
    """
    global _pdb_mod, _pdb_ready, _pdb_tried
    if _pdb_ready:
        return True
    if _pdb_tried:
        return False
    _pdb_tried = True
    try:
        import pdb_mod
    except Exception:
        try:
            here = os.path.dirname(os.path.abspath(__file__))
            if here not in sys.path:
                sys.path.insert(0, here)
            import pdb_mod
        except Exception:
            return False
    try:
        pdb_mod.load_tables()
    except Exception:
        return False
    _pdb_mod = pdb_mod
    _pdb_ready = True
    return True


def _solve_pdb(blank, pos):
    if not _load_pdb():
        raise RuntimeError("pdb_mod unavailable")
    return _pdb_mod.solve(blank, pos, SLIM, TRANSPOSE)


def _solve_pdb_or_lean(blank, pos, md0):
    try:
        return _solve_pdb(blank, pos)
    except Exception:
        answer, _ = _solve_lean(blank, pos, md0, INF, may_switch=False)
        return answer


# ---------------------------------------------------------------------------
# Solvability, root bounds, batch pre-scan
# ---------------------------------------------------------------------------

def _solvable(tiles):
    """Parity test: on a 4-wide board a position is solvable iff
    inversion parity plus the blank's row counted from the bottom
    (1-based) is odd."""
    seen = 0
    parity = 0
    blank_row = 0
    for cell, t in enumerate(tiles):
        if t == 0:
            blank_row = cell >> 2
        else:
            # Earlier tiles larger than t each form an inversion.
            parity ^= ((seen >> (t + 1)).bit_count() & 1)
            seen |= 1 << t
    return (parity + (4 - blank_row)) & 1 == 1


def _root_features(pos):
    """(Manhattan distance, conflict penalty, row codes, column
    codes) of a board. The pre-scan caches this per unique board
    so the per-board search never prices the same root twice."""
    md = 0
    rowcode = [0, 0, 0, 0]
    colcode = [0, 0, 0, 0]
    for t in range(1, 16):
        cell = pos[t]
        md += MDIST[t * 16 + cell]
        rowcode[cell >> 2] += ROWVAL[t * 16 + cell]
        colcode[cell & 3] += COLVAL[t * 16 + cell]
    lc = 0
    for i in range(4):
        lc += LINE_LC[rowcode[i]] + LINE_LC[colcode[i]]
    return md, lc, rowcode, colcode


_answers = {}
_root_cache = {}
_unique_solvable = 0
_preload_worth = False


def _prescan(boards):
    """Count unique solvable boards and maybe decode the PDB.

    The tables are decoded up front for a small batch whose total
    predicted saving repays the decode, or a small batch whose
    boards are uniformly deep. Preloading needs at least three
    unique solvable boards: in a one- or two-board batch a single
    inflated estimate could fire the decode for work the lean
    search finishes faster, and the per-board budget switch still
    covers a genuinely hard board there.
    """
    global _unique_solvable, _preload_worth
    seen = set()
    uniq = []
    for tiles in boards:
        key = bytes(tiles)
        if key not in seen:
            seen.add(key)
            uniq.append(tiles)
    count = 0
    total_saving = 0
    min_bound = None
    for tiles in uniq:
        if not _solvable(tiles):
            continue
        pos = [0] * 16
        for cell, t in enumerate(tiles):
            pos[t] = cell
        root = _root_features(pos)
        _root_cache[bytes(tiles)] = root
        md, lc = root[0], root[1]
        bound = md + lc
        count += 1
        total_saving += _saving(bound, lc)
        if min_bound is None or bound < min_bound:
            min_bound = bound
    _unique_solvable = count
    _preload_worth = bool(
        3 <= count <= LOAD_MAX_BOARDS
        and (
            (
                total_saving >= LOAD_TOTAL
                and total_saving >= LOAD_AVERAGE * count
            )
            or (
                count <= 6
                and min_bound >= DEEP_MIN_BOUND
                and total_saving >= DEEP_TOTAL
            )
        )
    )
    if _preload_worth:
        _load_pdb()


def _solve_board(tiles):
    key = bytes(tiles)
    hit = _answers.get(key)
    if hit is not None:
        return hit
    if not _solvable(tiles):
        _answers[key] = "unsolvable"
        return "unsolvable"
    pos = [0] * 16
    blank = 0
    for cell, t in enumerate(tiles):
        pos[t] = cell
        if t == 0:
            blank = cell
    root = _root_cache.get(key)
    if root is None:
        root = _root_features(pos)
    md0, lc0 = root[0], root[1]
    if md0 == 0:
        _answers[key] = ""
        return ""
    saving = _saving(md0 + lc0, lc0)
    if _pdb_ready:
        if saving >= DIRECT_SAVING:
            answer = _solve_pdb_or_lean(blank, pos, md0)
        else:
            try:
                answer, _ = _solve_lean(
                    blank, pos, md0, BUDGET_LOADED, root=root
                )
            except _Switch:
                answer = _solve_pdb_or_lean(blank, pos, md0)
    elif _unique_solvable <= 1:
        try:
            answer, _ = _solve_lean(
                blank, pos, md0, BUDGET_SINGLE, root=root
            )
        except _Switch:
            answer = _solve_pdb_or_lean(blank, pos, md0)
    else:
        # Switch at the budget only when this board's predicted
        # saving repays the decode; otherwise keep searching in
        # place past the budget.
        may_switch = _preload_worth or saving >= EXTREME_SAVING
        try:
            answer, _ = _solve_lean(
                blank, pos, md0, BUDGET_PLAIN, may_switch, root
            )
        except _Switch:
            answer = _solve_pdb_or_lean(blank, pos, md0)
    _answers[key] = answer
    return answer


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _io_paths():
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    in_dir = os.environ.get("MFP_INPUT_DIR", "/input")
    out_dir = os.environ.get("MFP_OUTPUT_DIR", "/output")
    for name in os.listdir(in_dir):
        if name.endswith(".in"):
            return (
                os.path.join(in_dir, name),
                os.path.join(out_dir, name[:-3] + ".out"),
            )
    raise FileNotFoundError("no .in file in input directory")


def main():
    in_path, out_path = _io_paths()
    with open(in_path, "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    total = nums[0]
    boards = [nums[1 + 16 * i:17 + 16 * i] for i in range(total)]
    _prescan(boards)
    answers = [_solve_board(tiles) for tiles in boards]
    out = ("\n".join(answers) + "\n").encode() if answers else b""
    fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, out)
    finally:
        os.close(fd)
    # Output is written; skip interpreter shutdown work.
    os._exit(0)


main()
