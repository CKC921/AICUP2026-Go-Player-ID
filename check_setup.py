#!/usr/bin/env python3
"""
AI CUP 2026 圍棋競賽：環境與資料檢查（第一步用）

用法（放在 tutorial 資料夾，也就是 training/ 和 tests/ 所在的那一層）：
    python check_setup.py            # 完整檢查（讀全部 100 萬盤，約 1–3 分鐘）
    python check_setup.py --quick    # 每個訓練檔只讀前 20,000 列，用來快速確認

會檢查：
  1. Python / 套件 / GPU / 磁碟 / 記憶體
  2. training/ 10 個檔：列數、欄位、等級、執色、讓子 HD[n]（確認是 v1.1）
  3. tests/ 10 個檔（含競賽一 11/11 新增的 test2 / candidates2）：題數、盤數、候選池、前綴
  4. 隨機抽幾盤用 sgfmill 實際重播，確認解析沒問題

最後印出 PASS / WARN / FAIL 摘要，把整段輸出貼回來即可。
"""
import argparse
import os
import platform
import random
import re
import shutil
import sys
from collections import Counter, defaultdict

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
TRAIN_COLS = ['player_id', 'game_id', 'rank', 'color', 'sgf_content']
CAND_COLS = ['game_id', 'player_id', 'sgf_content', 'color']

# 測試檔清單（依官方 tutorial 11/11 版 README）
# (檔名, 題號前綴, 每題盤數下限, 上限)
QUESTION_FILES = [
    ('rank_prediction_test_public.csv',          'pub_',   5, 20),
    ('rank_prediction_test_private.csv',         'priv_',  5, 20),
    ('player_identification_test_public.csv',    'pub_',   5, 20),
    ('player_identification_test_private.csv',   'priv_',  5, 20),
    ('player_identification_test2_public.csv',   'pub2_',  1, 5),   # 11/11 新增
    ('player_identification_test2_private.csv',  'priv2_', 1, 5),   # 11/11 新增
]
# (檔名, 前綴, 預期玩家數（None=官方沒寫）, 每人盤數)
CANDIDATE_FILES = [
    ('player_identification_candidates_public.csv',   'pub_',   400,  100),
    ('player_identification_candidates_private.csv',  'priv_',  400,  100),
    ('player_identification_candidates2_public.csv',  'pub2_',  None, 10),   # 11/11 新增
    ('player_identification_candidates2_private.csv', 'priv2_', None, 10),
]

MOVE_RE = re.compile(r';([BW])\[([a-s]{0,2})\]')
HD_RE = re.compile(r'HD\[(\d+)\]')

problems = []   # (level, message)


def report(level, msg):
    problems.append((level, msg))
    print(f'  [{level}] {msg}')


def section(title):
    print('\n' + '=' * 64 + f'\n{title}\n' + '=' * 64)


# ----------------------------------------------------------------------------
# 1. 環境
# ----------------------------------------------------------------------------
def check_environment(root):
    section('1. 環境')
    print(f'  OS        : {platform.platform()}')
    print(f'  Python    : {sys.version.split()[0]}')
    if sys.version_info < (3, 9):
        report('WARN', 'Python 版本低於 3.9，建議 3.10（tutorial 測試版本）')

    for mod in ['numpy', 'pandas', 'sgfmill', 'webdataset', 'matplotlib']:
        try:
            m = __import__(mod)
            print(f'  {mod:<10}: {getattr(m, "__version__", "ok")}')
        except ImportError:
            level = 'FAIL' if mod in ('numpy', 'pandas', 'sgfmill') else 'WARN'
            report(level, f'缺少套件 {mod}（pip install {mod}）')

    # GPU
    try:
        import torch
        print(f'  torch     : {torch.__version__} (CUDA build {torch.version.cuda})')
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                gb = p.total_memory / 1024 ** 3
                cap = f'sm_{p.major}{p.minor}'
                print(f'  GPU {i}     : {p.name}, {gb:.1f} GB VRAM, compute {cap}')
                if gb < 9:
                    report('WARN', f'GPU {i} 只有 {gb:.1f} GB：棋力預測 baseline 要把 '
                                   'BATCH_SIZE 調小（128≈4.5GB, 64≈2.5GB）')
                # RTX 50 系列是 sm_120，tutorial 寫的 cu124 版 torch 沒有它的 kernel
                archs = torch.cuda.get_arch_list()
                if cap not in archs and f'compute_{p.major}{p.minor}' not in archs:
                    report('FAIL', f'目前的 torch 不支援 {p.name}（{cap}）。'
                                   'RTX 50 系列請改裝 cu128 版：pip install --force-reinstall torch '
                                   '--index-url https://download.pytorch.org/whl/cu128')
            # 真的在 GPU 上跑一次卷積，確認 kernel 能用（光看 is_available 不夠）
            try:
                x = torch.randn(8, 17, 19, 19, device='cuda')
                w = torch.randn(32, 17, 3, 3, device='cuda')
                torch.nn.functional.conv2d(x, w, padding=1).sum().item()
                print('  GPU 測試 : 卷積運算 OK')
            except Exception as e:  # noqa: BLE001
                report('FAIL', f'GPU 卷積測試失敗：{str(e).splitlines()[0][:120]}')
        elif getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
            report('WARN', '偵測到 Apple MPS（Mac GPU），能跑但比 CUDA 慢很多；'
                           'notebook 的 NPROC 要設 1')
        else:
            report('FAIL', 'torch 看不到 GPU。若有 NVIDIA 卡，可能裝到 CPU 版 torch：'
                           'pip install torch --index-url https://download.pytorch.org/whl/cu124')
    except ImportError:
        report('FAIL', '缺少 torch')

    # 磁碟
    du = shutil.disk_usage(root)
    free_gb = du.free / 1024 ** 3
    print(f'  磁碟剩餘  : {free_gb:.1f} GB')
    if free_gb < 25:
        report('WARN', f'磁碟只剩 {free_gb:.1f} GB；兩題特徵合計約 17 GB，再加 checkpoint，建議 ≥ 25 GB')
    if hasattr(os, 'statvfs'):
        st = os.statvfs(root)
        print(f'  inode 剩餘: {st.f_favail:,}')
        if 0 < st.f_favail < 1_500_000:
            report('WARN', '剩餘 inode 少於 150 萬；玩家辨識 baseline 會產生約 100 萬個小檔')

    # CPU / RAM
    print(f'  CPU 核數  : {os.cpu_count()}')
    try:
        with open('/proc/meminfo') as f:
            mem = {l.split(':')[0]: int(l.split()[1]) for l in f}
        ram = mem['MemTotal'] / 1024 ** 2
        print(f'  RAM       : {ram:.1f} GB')
        if ram < 16:
            report('WARN', f'RAM {ram:.1f} GB；一次讀入 100 萬盤約需 4–6 GB，其他程式記得關')
    except (OSError, KeyError, ValueError):
        pass  # 非 Linux
    if platform.system() != 'Linux':
        report('WARN', '非 Linux：tutorial notebook 的多進程要把 NPROC 設 1（或把函式移到 .py）')


# ----------------------------------------------------------------------------
# 2. 訓練資料
# ----------------------------------------------------------------------------
def parse_hd(sgf):
    m = HD_RE.search(sgf)
    return int(m.group(1)) if m else None


def check_training(root, quick):
    import pandas as pd
    section('2. 訓練資料 training/')
    tdir = os.path.join(root, 'training')
    if not os.path.isdir(tdir):
        report('FAIL', f'找不到 {tdir}；請把 v1.1 解壓後的 training/ 放在這一層')
        return None

    nrows = 20_000 if quick else None
    player_levels = defaultdict(set)
    player_games = Counter()
    hd_all = Counter()
    samples = []
    print('  等級      列數   玩家數        黑 / 白   平均手數  有HD  讓子分布(HD0~4)')
    for lv in LEVELS:
        path = os.path.join(tdir, f'train_{lv}.csv')
        if not os.path.exists(path):
            report('FAIL', f'缺少 {path}')
            continue
        df = pd.read_csv(path, dtype=str, nrows=nrows, keep_default_na=False)
        if list(df.columns) != TRAIN_COLS:
            report('FAIL', f'train_{lv}.csv 欄位是 {list(df.columns)}，應為 {TRAIN_COLS}')
            continue
        if not quick and len(df) != 100_000:
            report('WARN', f'train_{lv}.csv 有 {len(df):,} 列（預期 100,000）')
        bad_rank = (df['rank'] != lv).sum()
        if bad_rank:
            report('FAIL', f'train_{lv}.csv 有 {bad_rank} 列 rank 不是 {lv}')
        bad_color = (~df['color'].isin(['B', 'W'])).sum()
        if bad_color:
            report('FAIL', f'train_{lv}.csv 有 {bad_color} 列 color 不是 B/W')
        dup = df['game_id'].duplicated().sum()
        if dup:
            report('WARN', f'train_{lv}.csv 檔內 game_id 重複 {dup} 次')

        hd = df['sgf_content'].map(parse_hd)
        has_hd = hd.notna().mean()
        hd_cnt = Counter(hd.dropna().astype(int))
        hd_all.update(hd_cnt)
        moves = df['sgf_content'].str.count(r';[BW]\[')
        nb = (df['color'] == 'B').sum()
        hd_str = ' '.join(f'{k}:{v / len(df):.1%}' for k, v in sorted(hd_cnt.items())[:5])
        print(f'  {lv:<4}{len(df):>9,}{df.player_id.nunique():>9,}'
              f'{nb:>9,} / {len(df) - nb:<7,}{moves.mean():>7.0f}{has_hd:>7.0%}  {hd_str}')
        if has_hd < 0.99:
            report('FAIL', f'train_{lv}.csv 只有 {has_hd:.0%} 的棋譜有 HD[n]：'
                           '這是 v1.0，請改下載 v1.1')

        for pid in df['player_id']:
            player_levels[pid].add(lv)
        player_games.update(df['player_id'])
        samples += df.sample(min(3, len(df)), random_state=0)[['sgf_content', 'color']] \
                     .assign(rank=lv).to_dict('records')

    if not player_games:
        return None

    # 玩家統計（決定競賽一的驗證集要怎麼模擬）
    g = sorted(player_games.values())
    n = len(g)
    print(f'\n  玩家總數 {n:,}；每人盤數 中位數 {g[n // 2]}、最多 {g[-1]}')
    for th in (25, 105, 120):
        print(f'  盤數 ≥ {th:<3} 的玩家：{sum(x >= th for x in g):,}')
    multi = sum(len(v) > 1 for v in player_levels.values())
    print(f'  出現在 2 個以上等級的玩家：{multi:,}')
    if quick:
        print('  （--quick 模式只讀部分資料，玩家統計僅供參考）')

    total = sum(hd_all.values())
    frac_hd2 = sum(v for k, v in hd_all.items() if k >= 2) / total if total else 0
    print(f'\n  整體讓子分布：' + ', '.join(f'HD{k}={v:,}' for k, v in sorted(hd_all.items())))
    print(f'  讓 2 子以上的棋譜佔 {frac_hd2:.1%}（HD1 = 不貼目、沒有讓子石）')
    return samples, tdir, frac_hd2


def inspect_handicap(tdir, frac_hd2):
    """抽幾盤 HD>=2 的棋譜，看讓子石是用 AB[] 擺，還是當成黑棋前幾手。
    這會影響之後的特徵抽取：讓子石沒擺上去，模型看到的盤面就是錯的。"""
    import pandas as pd
    path = os.path.join(tdir, 'train_D.csv')   # 低段位讓子最多
    if not os.path.exists(path):
        return
    df = pd.read_csv(path, dtype=str, nrows=50_000, keep_default_na=False)
    hd = df['sgf_content'].map(parse_hd)
    sub = df[hd >= 2].head(200)
    if sub.empty:
        print('  train_D 前 50,000 列沒有 HD≥2 的棋譜')
        return
    has_ab = sub['sgf_content'].str.contains(r'AB\[').mean()
    first_colors = Counter()
    lead_b = []
    for s in sub['sgf_content']:
        mv = MOVE_RE.findall(s)
        if mv:
            first_colors[mv[0][0]] += 1
        k = 0
        while k < len(mv) and mv[k][0] == 'B':
            k += 1
        lead_b.append((parse_hd(s), k))
    print(f'  HD≥2 抽 {len(sub)} 盤：含 AB[] 的比例 {has_ab:.0%}；第一手顏色 {dict(first_colors)}')
    same = sum(h == k for h, k in lead_b)
    print(f'  開頭連續黑棋手數 == HD 的盤數：{same}/{len(lead_b)}')
    print(f'  例：{sub["sgf_content"].iloc[0][:90]}...')
    if has_ab >= 0.5:
        report('WARN', '讓子石是用 AB[] 擺的；tutorial 的 utils.py 只讀 get_move()，'
                       '不會擺 AB[] 的子，之後的特徵抽取要另外處理')
    elif same > 0.8 * len(lead_b):
        print('  → 讓子石看起來是以「黑棋前 n 手」的形式寫在棋譜裡（重播時會自動擺上）')
    elif has_ab < 0.5:
        report('WARN', f'HD≥2 的棋譜（約 {frac_hd2:.1%}）沒有 AB[] 擺子，開頭也不是連續黑棋：'
                       '讓子石沒寫進棋譜，重播出來的盤面會少子。比例不高，baseline 可以先照跑；'
                       '之後做特徵時可以把 HD[n] 當成額外輸入')


# ----------------------------------------------------------------------------
# 3. 測試資料
# ----------------------------------------------------------------------------
def check_question_file(path, prefix, lo, hi):
    import pandas as pd
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    name = os.path.basename(path)
    sgf_cols = [c for c in df.columns if re.fullmatch(r'sgf_\d+', c)]
    k_max = len(sgf_cols)
    expected = (['question_id', 'num_games'] + [f'sgf_{k}' for k in range(1, k_max + 1)]
                + [f'color_{k}' for k in range(1, k_max + 1)])
    if k_max == 0 or list(df.columns) != expected:
        report('FAIL', f'{name} 欄位不符預期（實際：{list(df.columns)[:4]}...）')
        return
    if len(df) != 400:
        report('WARN', f'{name} 有 {len(df)} 題（預期 400）')
    bad_prefix = (~df['question_id'].str.startswith(prefix)).sum()
    if bad_prefix:
        report('FAIL', f'{name} 有 {bad_prefix} 題的 question_id 不是 {prefix} 開頭')
    if df['question_id'].duplicated().any():
        report('FAIL', f'{name} question_id 有重複')
    ng = df['num_games'].astype(int)
    filled = sum((df[f'sgf_{k}'].str.strip() != '').astype(int) for k in range(1, k_max + 1))
    mismatch = (filled != ng).sum()
    if mismatch:
        report('FAIL', f'{name} 有 {mismatch} 題實際棋譜數 ≠ num_games')
    if ng.min() < lo or ng.max() > hi:
        report('WARN', f'{name} 每題盤數 {ng.min()}–{ng.max()}，跟 README 寫的 {lo}–{hi} 不同')
    bad_color = 0
    for k in range(1, k_max + 1):
        m = df[f'sgf_{k}'].str.strip() != ''
        bad_color += (~df.loc[m, f'color_{k}'].isin(['B', 'W'])).sum()
    if bad_color:
        report('FAIL', f'{name} 有 {bad_color} 個有棋譜的格子 color 不是 B/W')
    dist = dict(sorted(Counter(ng).items())) if hi <= 5 else f'平均 {ng.mean():.1f}'
    print(f'  {name:<46} {len(df):>4} 題，每題 {ng.min()}–{ng.max()} 盤（{dist}）')


def check_candidates(path, prefix, n_players, per_player):
    import pandas as pd
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    name = os.path.basename(path)
    if list(df.columns) != CAND_COLS:
        report('FAIL', f'{name} 欄位是 {list(df.columns)}，應為 {CAND_COLS}')
        return
    per = df['player_id'].value_counts()
    if not df['player_id'].str.startswith(prefix + 'p_').all():
        report('FAIL', f'{name} 有 player_id 不是 {prefix}p_ 開頭')
    if not df['game_id'].str.startswith(prefix).all():
        report('FAIL', f'{name} 有 game_id 不是 {prefix} 開頭')
    print(f'  {name:<46} {len(df):>6,} 盤，{len(per):,} 位玩家，每人 {per.min()}–{per.max()} 盤')
    if n_players is not None and len(per) != n_players:
        report('WARN', f'{name} 有 {len(per)} 位玩家（預期 {n_players}）')
    if per.min() != per_player or per.max() != per_player:
        report('WARN', f'{name} 每人盤數 {per.min()}–{per.max()}（README 寫 {per_player}）')


def check_tests(root):
    section('3. 測試資料 tests/')
    tdir = os.path.join(root, 'tests')
    if not os.path.isdir(tdir):
        report('FAIL', f'找不到 {tdir}；請從 AIdea 兩個競賽頁下載測試集')
        return
    for fname, prefix, lo, hi in QUESTION_FILES:
        p = os.path.join(tdir, fname)
        if os.path.exists(p):
            check_question_file(p, prefix, lo, hi)
        else:
            report('FAIL', f'缺少 tests/{fname}')
    for fname, prefix, n_players, per_player in CANDIDATE_FILES:
        p = os.path.join(tdir, fname)
        if os.path.exists(p):
            check_candidates(p, prefix, n_players, per_player)
        else:
            report('FAIL', f'缺少 tests/{fname}')
    known = {f for f, *_ in QUESTION_FILES} | {f for f, *_ in CANDIDATE_FILES}
    others = sorted(f for f in set(os.listdir(tdir)) - known
                    if not f.startswith(('sample_submission', 'README')))
    if others:
        print(f'  其他檔案：{others}（如果是上面缺少的檔案改了名，請貼給我）')


# ----------------------------------------------------------------------------
# 4. SGF 重播
# ----------------------------------------------------------------------------
def check_sgf_replay(samples):
    section('4. SGF 重播測試（sgfmill）')
    try:
        from sgfmill import sgf, boards
    except ImportError:
        report('FAIL', '沒有 sgfmill，無法測試')
        return
    ok = 0
    for s in samples:
        try:
            game = sgf.Sgf_game.from_string(s['sgf_content'])
            board = boards.Board(game.get_size())
            ab, aw, _ = game.get_root().get_setup_stones()
            for (r, c) in ab:
                board.play(r, c, 'b')
            for (r, c) in aw:
                board.play(r, c, 'w')
            n = 0
            for node in game.get_main_sequence()[1:]:
                color, mv = node.get_move()
                if color and mv:
                    board.play(mv[0], mv[1], color)
                    n += 1
            ok += 1
        except Exception as e:  # noqa: BLE001
            report('FAIL', f'{s["rank"]} 等級的一盤棋解析失敗：{e!r}')
    print(f'  抽樣 {len(samples)} 盤，成功重播 {ok} 盤')


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.', help='training/ 與 tests/ 所在資料夾')
    ap.add_argument('--quick', action='store_true', help='每個訓練檔只讀前 20,000 列')
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    print(f'檢查資料夾：{root}')

    check_environment(root)
    res = check_training(root, args.quick)
    if res:
        samples, tdir, frac_hd2 = res
        inspect_handicap(tdir, frac_hd2)
    check_tests(root)
    if res:
        check_sgf_replay(samples)

    section('摘要')
    fails = [m for lv, m in problems if lv == 'FAIL']
    warns = [m for lv, m in problems if lv == 'WARN']
    for m in fails:
        print(f'  FAIL  {m}')
    for m in warns:
        print(f'  WARN  {m}')
    if not fails:
        print('  PASS  沒有致命問題，可以開始跑 baseline' if not warns
              else '  PASS（有警告）  沒有致命問題，看一下上面的 WARN')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
