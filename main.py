import os
import sys

# Manhattan distance for tile t at position p: MD[t * 16 + p]
MD = [0] * 256
for _t in range(1, 16):
    _gr, _gc = divmod(_t - 1, 4)
    for _p in range(16):
        _r, _c = divmod(_p, 4)
        MD[_t * 16 + _p] = abs(_r - _gr) + abs(_c - _gc)

# Goal row / column of each tile.
GROW = [0] * 16
GCOL = [0] * 16
for _t in range(1, 16):
    GROW[_t], GCOL[_t] = divmod(_t - 1, 4)

# Lines 0..3 are rows, 4..7 are columns. LINE_POS[line] is its cells in
# order; LINE_CODE[line][tile] is the tile's goal coordinate along the line
# when the tile belongs to that line, else 4.
LINE_POS = []
LINE_CODE = []
for _r in range(4):
    LINE_POS.append((_r * 4, _r * 4 + 1, _r * 4 + 2, _r * 4 + 3))
    LINE_CODE.append(tuple(GCOL[t] if t and GROW[t] == _r else 4
                           for t in range(16)))
for _c in range(4):
    LINE_POS.append((_c, _c + 4, _c + 8, _c + 12))
    LINE_CODE.append(tuple(GROW[t] if t and GCOL[t] == _c else 4
                           for t in range(16)))
LINE_POS = tuple(LINE_POS)
LINE_CODE = tuple(LINE_CODE)

# Moves of the blank in canonical order D, L, R, U.
# MOVES[blank] = tuple of (direction, new_blank, line_a, line_b, line_c)
# where the three lines are the ones whose conflicts a move can change.
# The opposite of direction d is 3 - d.
MOVES = []
for _b in range(16):
    _r, _c = divmod(_b, 4)
    _m = []
    if _r < 3:
        _m.append((0, _b + 4, _r, _r + 1, _c + 4))
    if _c > 0:
        _m.append((1, _b - 1, _c + 4, _c + 3, _r))
    if _c < 3:
        _m.append((2, _b + 1, _c + 4, _c + 5, _r))
    if _r > 0:
        _m.append((3, _b - 4, _r, _r - 1, _c + 4))
    MOVES.append(tuple(_m))
MOVES = tuple(MOVES)
DIRCH = "DLRU"


def _conflict_table():
    # Index by base-5 digits: each cell is a goal coordinate 0..3 for a tile
    # belonging to the line, or 4 for any other tile / the blank.
    table = [0] * 625
    for idx in range(625):
        seq = []
        x = idx
        for _ in range(4):
            d = x % 5
            x //= 5
            if d < 4:
                seq.append(d)
        table[idx] = line_conflicts(seq)
    return table


def line_conflicts(seq):
    # seq: goal coordinates of the tiles that belong to this line, in board
    # order. Conflicts = minimum tiles to remove so the rest is increasing.
    n = len(seq)
    if n < 2:
        return 0
    # Longest increasing subsequence length for n <= 4.
    lis = [1] * n
    best = 1
    for i in range(n):
        for j in range(i):
            if seq[j] < seq[i] and lis[j] + 1 > lis[i]:
                lis[i] = lis[j] + 1
        if lis[i] > best:
            best = lis[i]
    return n - best


CONFLICT5 = _conflict_table()


def solvable(board, blank):
    inv = 0
    tiles = [t for t in board if t]
    for i in range(15):
        ti = tiles[i]
        for j in range(i + 1, 15):
            if tiles[j] < ti:
                inv += 1
    # Blank row counted from the bottom, starting at 1.
    return (inv + 4 - blank // 4) % 2 == 1


def solve(board):
    """Canonical (D<L<R<U first) shortest solution, or 'unsolvable'."""
    md0 = 0
    blank = 15
    for p in range(16):
        t = board[p]
        if t:
            md0 += MD[t * 16 + p]
        else:
            blank = p
    if md0 == 0:
        return ""
    if not solvable(board, blank):
        return "unsolvable"

    # Per-line linear-conflict counts, kept current during the search.
    lines = [0] * 8

    def line_conf(idx):
        p0, p1, p2, p3 = LINE_POS[idx]
        code = LINE_CODE[idx]
        return CONFLICT5[code[board[p0]] + 5 * code[board[p1]]
                         + 25 * code[board[p2]] + 125 * code[board[p3]]]

    lc0 = 0
    for i in range(8):
        lines[i] = line_conf(i)
        lc0 += lines[i]
    lc0 *= 2

    path = []
    # A transposition table pays off only on deep boards.
    visited = {} if md0 >= 24 else None
    moves = MOVES
    mdtab = MD
    dirch = DIRCH
    line_pos = LINE_POS
    line_code = LINE_CODE
    conflict5 = CONFLICT5
    INF = 10 ** 9

    def dfs(g, bound, blank, prev, md, lc):
        f = g + md + lc
        if f > bound:
            return f
        if md == 0:
            return -1
        if visited is not None:
            key = bytes(board)
            if visited.get(key, 99) <= g:
                return INF
            visited[key] = g
        nxt = INF
        ng = g + 1
        opp = 3 - prev
        for d, nb, la, lb, lc_line in moves[blank]:
            if d == opp:
                continue
            tile = board[nb]
            nmd = md + mdtab[tile * 16 + blank] - mdtab[tile * 16 + nb]
            if ng + nmd > bound:
                # Even with zero conflicts this move is over the bound.
                # ng + nmd is a lower bound on its f, with the right parity.
                cand = ng + nmd
                if cand < nxt:
                    nxt = cand
                continue
            # Apply the move and refresh the three affected lines.
            board[blank] = tile
            board[nb] = 0
            oa, ob, oc = lines[la], lines[lb], lines[lc_line]
            for idx in (la, lb, lc_line):
                p0, p1, p2, p3 = line_pos[idx]
                code = line_code[idx]
                lines[idx] = conflict5[code[board[p0]]
                                       + 5 * code[board[p1]]
                                       + 25 * code[board[p2]]
                                       + 125 * code[board[p3]]]
            nlc = lc + 2 * (lines[la] + lines[lb] + lines[lc_line]
                            - oa - ob - oc)
            path.append(dirch[d])
            res = dfs(ng, bound, nb, d, nmd, nlc)
            if res == -1:
                return -1
            path.pop()
            lines[la], lines[lb], lines[lc_line] = oa, ob, oc
            board[nb] = tile
            board[blank] = 0
            if res < nxt:
                nxt = res
        return nxt

    bound = md0 + lc0
    while True:
        if visited is not None:
            visited.clear()
        res = dfs(0, bound, blank, -1, md0, lc0)
        if res == -1:
            return "".join(path)
        bound = res


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
    else:
        name = "stdin.in"
        data = sys.stdin.buffer.read()
    nums = list(map(int, data.split()))
    count = nums[0] if nums else 0
    answers = []
    seen = {}
    for k in range(count):
        board = nums[1 + k * 16:1 + (k + 1) * 16]
        key = bytes(board)
        ans = seen.get(key)
        if ans is None:
            ans = solve(board)
            seen[key] = ans
        answers.append(ans)
    out = "\n".join(answers)
    if answers:
        out += "\n"
    if names:
        stem = name[:-3] if name.endswith(".in") else name
        with open("/output/" + stem + ".out", "w") as fh:
            fh.write(out)
    else:
        sys.stdout.write(out)


if __name__ == "__main__":
    main()
