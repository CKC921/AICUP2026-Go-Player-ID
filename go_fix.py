"""讓子棋修正（依官方 Q&A Q13，2026-10-22 版）。所有特徵抽取都要先經過這裡。

讓子棋（HD[2]～HD[9]）的 SGF：
  1. 沒有記錄讓子石 → 依標準星位補上黑子（AB）
  2. 著手的 B/W 標記與實際相反（第一手標 B 的其實是白棋）→ 對調
  3. color 欄位：用資料驗證過，**已經是實際顏色，不需對調**
     （讓子棋中 D/C 玩家多為 B（受讓、實際執黑），6D 玩家 72.5% 為 W（上手）；
       36,421 盤讓子棋前 10 手都沒有落在讓子石位置，HD0 對照組是 95.9%）
HD[0]（互先）與 HD[1]（讓先）不需處理。

用法：
  from go_fix import fix_sgf, parse_game
  sgf = fix_sgf(raw_sgf)                     # 修正後的 SGF 字串（含 AB、PL）
  hd, stones, moves = parse_game(raw_sgf)    # 不經 sgfmill 的快速解析（已修正）
     stones: 讓子石 [(row, col), ...]（黑）
     moves:  [(color 'b'/'w', (row, col) 或 None=pass), ...]（實際顏色）
     座標：row 0 = SGF 第一列（a），col 0 = SGF 第一行（a）
"""
import re

HANDICAP_POINTS = {
    2: ['pd', 'dp'],
    3: ['pd', 'dp', 'dd'],
    4: ['pd', 'dp', 'dd', 'pp'],
    5: ['pd', 'dp', 'dd', 'pp', 'jj'],
    6: ['pd', 'dp', 'dd', 'pp', 'dj', 'pj'],
    7: ['pd', 'dp', 'dd', 'pp', 'dj', 'pj', 'jj'],
    8: ['pd', 'dp', 'dd', 'pp', 'dj', 'pj', 'jd', 'jp'],
    9: ['pd', 'dp', 'dd', 'pp', 'dj', 'pj', 'jd', 'jp', 'jj'],
}
HD_RE = re.compile(r'HD\[(\d+)\]')
MOVE_RE = re.compile(r';([BW])\[([a-s]{2})?\]')


def get_hd(sgf):
    m = HD_RE.search(sgf)
    return int(m.group(1)) if m else 0


def _swap(m):
    return ';' + ('W' if m.group(1) == 'B' else 'B') + '[' + (m.group(2) or '') + ']'


def fix_sgf(sgf):
    """回傳修正後的 SGF。HD<2 原樣回傳。"""
    hd = get_hd(sgf)
    if hd < 2:
        return sgf
    body = MOVE_RE.sub(_swap, sgf)
    setup = 'HA[%d]AB%sPL[W]' % (hd, ''.join('[%s]' % p for p in HANDICAP_POINTS[hd]))
    # 把 AB/PL 插在根節點（第一個 ';' 之後的屬性區，第一手之前）
    first_move = MOVE_RE.search(body)
    cut = first_move.start() if first_move else body.rfind(')')
    return body[:cut] + setup + body[cut:]


def sgf_point(p):
    """SGF 座標 'pd' → (row, col)，row 0 = 'a'。"""
    return ord(p[1]) - 97, ord(p[0]) - 97


def parse_game(sgf):
    """快速解析（不經 sgfmill），回傳 (hd, 讓子石, 著手)，皆為實際顏色。"""
    hd = get_hd(sgf)
    swap = hd >= 2
    stones = [sgf_point(p) for p in HANDICAP_POINTS.get(hd, [])] if swap else []
    moves = []
    for c, xy in MOVE_RE.findall(sgf):
        c = c.lower()
        if swap:
            c = 'w' if c == 'b' else 'b'
        moves.append((c, sgf_point(xy) if xy else None))
    return hd, stones, moves


if __name__ == '__main__':
    # Q13 文件裡的範例
    raw = '(;CA[UTF-8]HD[2]RE[W+R];B[pp];W[dd])'
    print(raw, '→', fix_sgf(raw))
    print(parse_game(raw))
