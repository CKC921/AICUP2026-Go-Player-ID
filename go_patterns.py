"""局部棋形：目標玩家每一手落點周圍的形狀（落子前的盤面），我方/對方/空/盤外編碼，8 種對稱正規化。

  game_patterns(sgf, color, max_moves) → (Counter 3×3 棋形, Counter 5×5 菱形棋形)
棋譜先經過 go_fix.parse_game（讓子棋補石、對調黑白）。
"""
from collections import Counter

from sgfmill import boards

from go_fix import parse_game

# 3×3：周圍 8 格；菱形：曼哈頓距離 ≤ 2 的 12 格（不含中心）
OFF3 = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]
OFF5 = [(dr, dc) for dr in range(-2, 3) for dc in range(-2, 3)
        if 0 < abs(dr) + abs(dc) <= 2]
SYMS = [lambda r, c: (r, c), lambda r, c: (c, -r), lambda r, c: (-r, -c), lambda r, c: (-c, r),
        lambda r, c: (r, -c), lambda r, c: (-c, -r), lambda r, c: (-r, c), lambda r, c: (c, r)]


def _perms(offs):
    """每種對稱變換下，offs[i] 會移到哪個位置 → 排列表。"""
    idx = {o: i for i, o in enumerate(offs)}
    return [[idx[f(*o)] for o in offs] for f in SYMS]


PERM3, PERM5 = _perms(OFF3), _perms(OFF5)


def _canon(states, perms):
    best = None
    for p in perms:
        code = 0
        for i in range(len(states)):
            code = code * 4 + states[p[i]]
        if best is None or code < best:
            best = code
    return best


def game_patterns(sgf, color, max_moves=999):
    hd, stones, moves = parse_game(sgf)
    b = boards.Board(19)
    for r, c in stones:
        b.play(18 - r, c, 'b')
    me = color.lower()
    c3, c5 = Counter(), Counter()
    n = 0
    for c, mv in moves:
        if mv is None:
            continue
        r, col = 18 - mv[0], mv[1]
        if c == me and n < max_moves:
            n += 1
            st = []
            for dr, dc in OFF5:
                rr, cc = r + dr, col + dc
                if 0 <= rr < 19 and 0 <= cc < 19:
                    v = b.get(rr, cc)
                    st.append(0 if v is None else (1 if v == me else 2))
                else:
                    st.append(3)
            s5 = st
            pos5 = {o: s for o, s in zip(OFF5, s5)}
            s3 = [pos5[o] if o in pos5 else _get(b, r + o[0], col + o[1], me) for o in OFF3]
            c3[_canon(s3, PERM3)] += 1
            c5[_canon(s5, PERM5)] += 1
        try:
            b.play(r, col, c)
        except ValueError:
            break
    return c3, c5


def _get(b, r, c, me):
    if not (0 <= r < 19 and 0 <= c < 19):
        return 3
    v = b.get(r, c)
    return 0 if v is None else (1 if v == me else 2)
