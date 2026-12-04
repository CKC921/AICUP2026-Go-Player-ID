"""競賽一 v2 實驗：TF-IDF 加權的熱度圖、開局順序指紋、組合。

  python player_fp2.py eval        # 在模擬題上比較各種指紋（結果存 logs/player_fp2_val.csv）
  python player_fp2.py sweep 'h20i:1,p5i:2' ...   # 評估多個組合設定
  python player_fp2.py predict 'h20i:1,p5i:2' [輸出檔] [test2 用的設定]  # 產生 submission_player.csv
  設定格式：家族字母+K，字尾 i 表示用 idf，冒號後是權重。家族 h=熱度圖 o=第i手位置 p=自己前i手整串 s=含對手的前j手整串

每盤棋 → 一組 token 次數；玩家（每種執色）的 profile = 旗下棋局的 token 次數平均 × idf，
再 L2 normalize。查詢同理。分數 = 依查詢各執色盤數加權的 cosine。
idf 用候選池自己（同執色）的棋局計算：idf = log((N+1)/(df+1)) + 1。
"""
import glob
import json
import os
import math
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from go_fix import get_hd
from go_patterns import game_patterns
from player_fp import simulate, topk_score

PLY_RE = re.compile(r';([BW])\[([a-s]{2})?\]')
MAX_PLIES = 40


def parse_plies(sgf):
    """前 MAX_PLIES 手 → (落點陣列, 顏色陣列)。落點 0..360、pass = -1、沒有這一手 = -2；顏色 1=B 0=W。"""
    loc = np.full(MAX_PLIES, -2, np.int16)
    col = np.zeros(MAX_PLIES, np.int8)
    swap = get_hd(sgf) >= 2  # Q13：讓子棋的 B/W 標記與實際相反
    for j, (c, xy) in enumerate(PLY_RE.findall(sgf)[:MAX_PLIES]):
        loc[j] = (ord(xy[0]) - 97) * 19 + (ord(xy[1]) - 97) if xy else -1
        col[j] = (c == 'B') != swap
    return loc, col


# ---------------------------------------------------------------- token 家族
def tokens(gid, color, fam, K):
    if fam in ('l', 'm'):      # 局部棋形：l = 3×3、m = 5×5 菱形（K 不使用）
        return PAT[gid][0 if fam == 'l' else 1]
    loc, col = LOC[gid].tolist(), COL[gid].tolist()
    n = sum(1 for l in loc if l != -2)
    plies = list(zip(['B' if c else 'W' for c in col[:n]], loc[:n]))
    tm = [l for c, l in plies if c == color and l >= 0]
    if fam == 'h':      # 熱度圖：前 K 手的落點
        return Counter(tm[:K])
    if fam == 'o':      # 第 i 手下在哪
        return Counter((i, l) for i, l in enumerate(tm[:K]))
    if fam == 'p':      # 自己前 i 手的整串落點（i = 1..K）
        return Counter(tuple(tm[:i]) for i in range(1, min(K, len(tm)) + 1))
    if fam == 's':      # 包含對手的前 j 手整串（j = 1..K），只取到目標玩家下完的那一手
        out = Counter()
        for j in range(1, min(K, len(plies)) + 1):
            if plies[j - 1][0] == color:
                out[tuple(l for _, l in plies[:j])] += 1
        return out
    raise ValueError(fam)


class Family:
    """一種 token 家族的 profile 建立與打分（倒排索引，稀疏）。"""

    def __init__(self, fam, K, idf=True):
        self.fam, self.K, self.idf = fam, K, idf

    def _game(self, gid, color):
        return tokens(gid, color, self.fam, self.K)

    def fit(self, cand):
        self.players = sorted(cand)
        self.index = {}
        self.idfw = {}
        for c in 'BW':
            dfc, N = Counter(), 0
            prof = []
            for p in self.players:
                tot = Counter()
                for g in cand[p].get(c, []):
                    t = self._game(g, c)
                    tot.update(t)
                    dfc.update(t.keys())
                    N += 1
                n = len(cand[p].get(c, []))
                prof.append({k: v / n for k, v in tot.items()} if n else {})
            idf = {k: (math.log((N + 1) / (d + 1)) + 1) if self.idf else 1.0 for k, d in dfc.items()}
            self.idfw[c] = (idf, math.log(N + 1) + 1 if self.idf else 1.0)
            post = defaultdict(lambda: ([], []))
            for i, pr in enumerate(prof):
                v = {k: x * idf[k] for k, x in pr.items()}
                nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
                for k, x in v.items():
                    post[k][0].append(i)
                    post[k][1].append(x / nrm)
            self.index[c] = {k: (np.array(a), np.array(b, np.float32)) for k, (a, b) in post.items()}
        return self

    def score(self, query):
        tot_games = sum(len(query.get(c, [])) for c in 'BW')
        s = np.zeros(len(self.players), np.float32)
        for c in 'BW':
            gs = query.get(c, [])
            if not gs:
                continue
            tot = Counter()
            for g in gs:
                tot.update(self._game(g, c))
            idf, unk = self.idfw[c]
            v = {k: x / len(gs) * idf.get(k, unk) for k, x in tot.items()}
            nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
            sc = np.zeros(len(self.players), np.float32)
            for k, x in v.items():
                if k in self.index[c]:
                    ii, ww = self.index[c][k]
                    sc[ii] += ww * (x / nrm)
            s += (len(gs) / tot_games) * sc
        return s


RANKLP = {}    # gid → (10,) 每盤棋的等級 log 機率（棋力模型輸出，log_softmax 後）


class RankFilter:
    """棋力過濾：查詢和候選人各自把旗下棋局的等級 log 機率加總 → 等級分布 p_q、p_c，
    相容度 = log Σ_k p_q(k)·p_c(k)（兩人同等級的機率）。在設定中寫成 'r:權重'。
    注意：模擬題的玩家不能出現在棋力模型的訓練資料裡，否則等級估得過準、驗證分數虛高。"""

    def __init__(self, temp=1.0):
        self.temp = temp

    def _dist(self, gids):
        if not gids:
            return None
        z = sum(RANKLP[g] for g in gids) * self.temp
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()

    def fit(self, cand):
        self.players = sorted(cand)
        self.P = np.stack([self._dist(cand[p].get('B', []) + cand[p].get('W', [])) for p in self.players])
        return self

    def score(self, query):
        pq = self._dist(query.get('B', []) + query.get('W', []))
        return np.log(self.P @ pq + 1e-9).astype(np.float32)


CONFIGS = {
    # 名稱: [(家族, K, 是否用 idf, 權重), ...]
    'H5': [('h', 5, False, 1)],
    'H5_idf': [('h', 5, True, 1)],
    'H10_idf': [('h', 10, True, 1)],
    'H20_idf': [('h', 20, True, 1)],
    'H40_idf': [('h', 40, True, 1)],
    'O5': [('o', 5, False, 1)],
    'O5_idf': [('o', 5, True, 1)],
    'O10_idf': [('o', 10, True, 1)],
    'O20_idf': [('o', 20, True, 1)],
    'P3_idf': [('p', 3, True, 1)],
    'P5_idf': [('p', 5, True, 1)],
    'P8_idf': [('p', 8, True, 1)],
    'S6_idf': [('s', 6, True, 1)],
    'S10_idf': [('s', 10, True, 1)],
    'S16_idf': [('s', 16, True, 1)],
}


EMB = {}       # gid → 學習式 embedding（emb_train.py 輸出）


class EmbFamily:
    """學習式 embedding：玩家向量 = 旗下棋局向量的平均（再 normalize），cosine 相似度。'e:權重'。"""

    def _vec(self, gids):
        v = np.mean([EMB[g] for g in gids], 0).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)

    def fit(self, cand):
        self.players = sorted(cand)
        self.M = np.stack([self._vec(cand[p].get('B', []) + cand[p].get('W', [])) for p in self.players])
        return self

    def score(self, query):
        return self.M @ self._vec(query.get('B', []) + query.get('W', []))


TEMB = {}      # gid → 主幹特徵經 LDA 轉換後的每盤向量（trunk_submit.py 產生）


class TrunkFamily(EmbFamily):
    """主幹特徵：和 EmbFamily 一樣（每盤向量平均 → normalize → cosine），向量來自 TEMB。't:權重'。"""

    def _vec(self, gids):
        v = np.mean([TEMB[g] for g in gids], 0).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)


TEMB2 = {}     # gid → 第二組主幹特徵向量（例如 ArcFace head），'u:權重'


class TrunkFamily2(EmbFamily):
    def _vec(self, gids):
        v = np.mean([TEMB2[g] for g in gids], 0).astype(np.float32)
        return v / (np.linalg.norm(v) + 1e-9)


OEMB = {}      # gid → 這盤「對手那一方」的 H2d64 向量（已 normalize），'o:權重'


class OppFamily:
    """對手家族：題目每盤的對手 vs 候選人每盤的對手，取最高餘弦，再對題目各盤平均（同一批對手反覆對局的證據）。"""

    def fit(self, cand):
        self.players = sorted(cand)
        vecs, own = [], []
        for i, p in enumerate(self.players):
            for g in cand[p].get('B', []) + cand[p].get('W', []):
                if g in OEMB:
                    vecs.append(OEMB[g]); own.append(i)
        self.A = np.stack(vecs).astype(np.float32); self.own = np.array(own)
        return self

    def score(self, query):
        gs = [g for g in query.get('B', []) + query.get('W', []) if g in OEMB]
        out = np.zeros(len(self.players), np.float32)
        if not gs:
            return out
        S = np.stack([OEMB[g] for g in gs]).astype(np.float32) @ self.A.T          # (題目盤數, 候選棋局數)
        best = np.full((len(gs), len(self.players)), -1.0, np.float32)
        for j in range(len(gs)):
            np.maximum.at(best[j], self.own, S[j])
        return best.mean(0)


def make_family(f, K, idf):
    if f == 'o':
        return OppFamily()
    if f == 'e':
        return EmbFamily()
    if f == 't':
        return TrunkFamily()
    if f == 'u':
        return TrunkFamily2()
    if f == 'r':        # 'r5' = 棋力過濾，溫度 0.5（K/10；只寫 'r' 時為 1.0）
        return RankFilter(temp=(K or 10) / 10)
    return Family(f, K, idf)


def run_config(cfg, cand, qs):
    fams = [(make_family(f, K, idf).fit(cand), w) for f, K, idf, w in cfg]
    players = fams[0][0].players
    pidx = {p: i for i, p in enumerate(players)}
    res = defaultdict(list)
    per_fam_scores = []
    for p, n, q in qs:
        parts = [fm.score(q) for fm, _ in fams]
        per_fam_scores.append((pidx[p], n, parts))
        s = sum(w * x for (_, w), x in zip(fams, parts))
        res[n].append(topk_score(s, pidx[p]))
    out = {n: float(np.mean(v)) for n, v in res.items()}
    out['all'] = float(np.mean([x for v in res.values() for x in v]))
    return out, per_fam_scores


LOC = COL = None
SGF = None      # 原始棋譜（棋形要重播用）
PAT = {}        # gid → (Counter 3×3, Counter 5×5)


def _pat(args):
    return game_patterns(*args)


def ensure_patterns(gids, colors):
    """把需要的棋局的局部棋形算好放進 PAT（12 程序平行）。"""
    from multiprocessing import Pool
    todo = sorted(set(g for g in gids if g not in PAT))
    if not todo:
        return
    t0 = time.time()
    import os
    with Pool(int(os.environ.get('FP_PROCS', 12))) as pool:
        res = pool.map(_pat, [(SGF[g], colors[g]) for g in todo], chunksize=64)
    PAT.update(zip(todo, res))
    print('棋形：%d 盤，%.1f 分' % (len(todo), (time.time() - t0) / 60), flush=True)


def load():
    global LOC, COL, SGF
    df = pd.concat([pd.read_csv(p, usecols=['player_id', 'game_id', 'rank', 'color', 'sgf_content'])
                    for p in sorted(glob.glob('training/train_*.csv'))], ignore_index=True)
    LOC = np.full((len(df), MAX_PLIES), -2, np.int16)
    COL = np.zeros((len(df), MAX_PLIES), np.int8)
    for i, sg in enumerate(df['sgf_content']):
        LOC[i], COL[i] = parse_plies(sg)
    SGF = df['sgf_content'].tolist()
    del df['sgf_content']
    d = df[['player_id', 'color']].copy()
    d['key'] = (df['rank'] + '_' + df['game_id']).values
    d['moves'] = np.arange(len(d))  # 模擬題裡放「列號」，打分時再查 LOC/COL
    return d


def summarize(name, kind_res):
    row = {'cfg': name}
    for kind in ('v1', 'v2'):
        evs = kind_res[kind]
        row[kind] = float(np.mean([e['all'] for e in evs]))
        for n in sorted(k for k in evs[0] if k != 'all'):
            row['%s_n%d' % (kind, n)] = float(np.mean([e[n] for e in evs]))
    row['avg'] = (row['v1'] + row['v2']) / 2
    return row


def fmt(row):
    by = lambda k, ns: ' '.join('%.3f' % row['%s_n%d' % (k, n)] for n in ns)
    return '%-22s v1 %.4f  v2 %.4f  avg %.4f | v1(5/10/15/20) %s | v2(1/2/3/5) %s' % (
        row['cfg'], row['v1'], row['v2'], row['avg'], by('v1', (5, 10, 15, 20)), by('v2', (1, 2, 3, 5)))


def main_eval():
    t0 = time.time()
    d = load()
    print('解析 %d 盤，%.1f 分' % (len(d), (time.time() - t0) / 60), flush=True)
    sims = {kind: [simulate(d, kind, s) for s in (0, 1, 2)] for kind in ('v1', 'v2')}
    rows = []
    cache = {}
    for name, cfg in CONFIGS.items():
        kr = {}
        for kind in ('v1', 'v2'):
            kr[kind] = []
            for si, (cand, qs) in enumerate(sims[kind]):
                ev, parts = run_config(cfg, cand, qs)
                kr[kind].append(ev)
                cache[(name, kind, si)] = parts
        row = summarize(name, kr)
        rows.append(row)
        print(fmt(row), flush=True)

    # 組合：熱度圖（idf）＋ 順序指紋，權重掃描（用快取的分項分數，不必重算）
    print('\n--- 組合 ---', flush=True)
    base_names = ['H5_idf', 'H10_idf', 'H20_idf']
    seq_names = ['O10_idf', 'P5_idf', 'S10_idf', 'S16_idf']
    for a in base_names:
        for b in seq_names:
            for w in (0.25, 0.5, 1.0, 2.0):
                kr = {}
                for kind in ('v1', 'v2'):
                    kr[kind] = []
                    for si in range(3):
                        res = defaultdict(list)
                        for (ti, n, pa), (_, _, pb) in zip(cache[(a, kind, si)], cache[(b, kind, si)]):
                            res[n].append(topk_score(pa[0] + w * pb[0], ti))
                        ev = {n: float(np.mean(v)) for n, v in res.items()}
                        ev['all'] = float(np.mean([x for v in res.values() for x in v]))
                        kr[kind].append(ev)
                row = summarize('%s+%.2f*%s' % (a, w, b), kr)
                rows.append(row)
                print(fmt(row), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv('logs/player_fp2_val.csv', index=False)
    for k in ('v1', 'v2', 'avg'):
        b = res.loc[res[k].idxmax()]
        print('最佳 %s：%s  v1 %.4f  v2 %.4f  avg %.4f' % (k, b['cfg'], b['v1'], b['v2'], b['avg']))
    print('總耗時 %.1f 分' % ((time.time() - t0) / 60))


def parse_cfg(text):
    """例：'h20i:1,p5i:2' → [('h',20,True,1.0),('p',5,True,2.0)]；字尾 i = 用 idf。"""
    out = []
    for part in text.split(','):
        tok, w = part.split(':')
        idf = tok.endswith('i')
        tok = tok.rstrip('i')
        out.append((tok[0], int(tok[1:] or 0), idf, float(w)))
    return out


def main_sweep(spec_list):
    """在同一批模擬題上評估多個組合設定（每個設定用 parse_cfg 格式）。"""
    t0 = time.time()
    d = load()
    sims = {kind: [simulate(d, kind, s) for s in (0, 1, 2)] for kind in ('v1', 'v2')}
    if any(f[0] in ('l', 'm') for spec in spec_list for f in parse_cfg(spec)):
        gids = [g for kind in sims for cand, qs in sims[kind]
                for gl in [*[x for c in cand.values() for x in c['B'] + c['W']],
                           *[x for _, _, q in qs for x in q['B'] + q['W']]] for g in [gl]]
        ensure_patterns(gids, d['color'].tolist())
    rows = []
    for spec in spec_list:
        cfg = parse_cfg(spec)
        kr = {kind: [run_config(cfg, c, q)[0] for c, q in sims[kind]] for kind in ('v1', 'v2')}
        row = summarize(spec, kr)
        rows.append(row)
        print(fmt(row), flush=True)
    pd.DataFrame(rows).to_csv('logs/player_fp2_sweep.csv', index=False)
    print('總耗時 %.1f 分' % ((time.time() - t0) / 60))


def score_matrix(cfg, cand, qs):
    """回傳 (fams, players, S[查詢, 候選人], 正解位置)。"""
    fams = [(make_family(f, K, idf).fit(cand), w) for f, K, idf, w in cfg]
    players = fams[0][0].players
    pidx = {p: i for i, p in enumerate(players)}
    S = np.stack([sum(w * fm.score(q) for fm, w in fams) for _, _, q in qs])
    return fams, players, S, np.array([pidx[p] for p, _, _ in qs])


def normalize(S, how, fams=None, cand=None, players=None):
    """候選池內的相似度正規化。how 例：'none'、'cslsq_k10_a1.0'、'cslsc_k10_a1.0'、'z'。"""
    if how == 'none':
        return S
    if how == 'z':
        return (S - S.mean(0)) / (S.std(0) + 1e-6)
    kind, k, a = how.split('_')
    k, a = int(k[1:]), float(a[1:])
    if kind == 'cslsq':      # r_c：候選人 c 和最像他的 k 個查詢的平均分數
        r = -np.sort(-S, 0)[:k].mean(0)
    else:                    # cslsc：r_c 用候選人自己當查詢、和其他候選人的分數估
        C = np.stack([sum(w * fm.score(cand[p]) for fm, w in fams) for p in players])
        np.fill_diagonal(C, -np.inf)
        r = -np.sort(-C, 1)[:, :k].mean(1)
    return S - a * r[None, :]


def eval_matrix(S, truth, ns):
    res = defaultdict(list)
    for i in range(len(S)):
        res[ns[i]].append(topk_score(S[i], truth[i]))
    out = {n: float(np.mean(v)) for n, v in res.items()}
    out['all'] = float(np.mean([x for v in res.values() for x in v]))
    return out


def main_norm_val(rank_tag, spec, norms, seeds=(0, 1, 2)):
    """test2 型模擬題（只用驗證玩家）上比較候選池內的正規化方法。"""
    t0 = time.time()
    d = load()
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    val_rows = np.where(meta['player_id'].isin(valp).values)[0]
    key2lp = dict(zip(meta['key'].values[val_rows], np.load(f'runs/{rank_tag}/val_logp.npy')))
    dv = d[d['player_id'].isin(valp)]
    for g, k in zip(dv['moves'], dv['key']):
        RANKLP[g] = key2lp[k]
    sims = [simulate(dv, 'v2', s) for s in seeds]
    gids = [x for cand, qs in sims for gl in cand.values() for x in gl['B'] + gl['W']]
    gids += [x for cand, qs in sims for _, _, q in qs for x in q['B'] + q['W']]
    ensure_patterns(gids, d['color'].tolist())
    cfg = parse_cfg(spec)
    mats = []
    for cand, qs in sims:
        fams, players, S, truth = score_matrix(cfg, cand, qs)
        mats.append((fams, players, S, truth, np.array([n for _, n, _ in qs]), cand))
    rows = []
    for how in norms:
        evs = [eval_matrix(normalize(S, how, fams, cand, players), truth, ns)
               for fams, players, S, truth, ns, cand in mats]
        row = {'norm': how, 'v2': float(np.mean([e['all'] for e in evs]))}
        for n in (1, 2, 3, 5):
            row['v2_n%d' % n] = float(np.mean([e[n] for e in evs]))
        rows.append(row)
        print('%-18s v2 %.4f | (1/2/3/5) %s' % (how, row['v2'], ' '.join('%.3f' % row['v2_n%d' % n] for n in (1, 2, 3, 5))), flush=True)
    pd.DataFrame(rows).to_csv('logs/player_norm_val.csv', index=False)
    print('總耗時 %.1f 分' % ((time.time() - t0) / 60))


def main_sweep_val(rank_tag, spec_list, seeds=(0, 1, 2)):
    """test2 型模擬題只從「棋力模型的驗證玩家」出題，棋力過濾才沒有洩漏。
    RANKLP 來自 runs/<rank_tag>/val_logp.npy（rank_v2 的驗證輸出）。"""
    t0 = time.time()
    d = load()
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    val_rows = np.where(meta['player_id'].isin(valp).values)[0]
    lp = np.load(f'runs/{rank_tag}/val_logp.npy')
    key2lp = dict(zip(meta['key'].values[val_rows], lp))
    dv = d[d['player_id'].isin(valp)]
    for g, k in zip(dv['moves'], dv['key']):
        RANKLP[g] = key2lp[k]
    if os.environ.get('EMB_RUN'):   # 例：EMB_RUN=runs-emb/A1
        ez = np.load(os.environ['EMB_RUN'] + '/val_emb.npz', allow_pickle=True)
        k2e = dict(zip(ez['key'], ez['emb']))
        for g, k in zip(dv['moves'], dv['key']):
            if k in k2e:
                EMB[g] = k2e[k]
        print('embedding：%d 盤' % len(EMB), flush=True)
    n15 = (dv.groupby('player_id').size() >= 15).sum()
    print('驗證玩家 %d 位，其中 ≥15 盤 %d 位' % (dv['player_id'].nunique(), n15), flush=True)
    sims = [simulate(dv, 'v2', s) for s in seeds]
    gids = [x for cand, qs in sims for gl in list(cand.values()) for x in gl['B'] + gl['W']]
    gids += [x for cand, qs in sims for _, _, q in qs for x in q['B'] + q['W']]
    if any(f[0] in ('l', 'm') for spec in spec_list for f in parse_cfg(spec)):
        ensure_patterns(gids, d['color'].tolist())
    rows = []
    for spec in spec_list:
        cfg = parse_cfg(spec)
        evs = [run_config(cfg, c, q)[0] for c, q in sims]
        row = {'cfg': spec, 'v2': float(np.mean([e['all'] for e in evs]))}
        for n in (1, 2, 3, 5):
            row['v2_n%d' % n] = float(np.mean([e[n] for e in evs]))
        rows.append(row)
        print('%-32s v2 %.4f | (1/2/3/5) %s' % (spec, row['v2'], ' '.join('%.3f' % row['v2_n%d' % n] for n in (1, 2, 3, 5))), flush=True)
    pd.DataFrame(rows).to_csv('logs/player_rankfilter_%s.csv' % rank_tag, index=False)
    print('總耗時 %.1f 分' % ((time.time() - t0) / 60))


def main_predict(spec, out_path='submission_player.csv', spec2=None, rank_npz=None, norm2='none', emb_npz=None, trunk_npz=None, trunk2_npz=None, opp_npz=None):
    """讀四個池的候選與題目，用指定設定排出前 5 名。spec2：test2 兩個池改用的設定（不給就同 spec）。"""
    global LOC, COL, SGF
    cfgs = {False: parse_cfg(spec), True: parse_cfg(spec2 or spec)}
    jobs = (('test_public', 'candidates_public'), ('test_private', 'candidates_private'),
            ('test2_public', 'candidates2_public'), ('test2_private', 'candidates2_private'))
    # 先把所有會用到的棋譜解析進 LOC/COL，用「列號」當 gid
    sgfs, colors, rows, gid_names = [], [], [], []
    pools = []
    for qsuf, csuf in jobs:
        cd = pd.read_csv(f'tests/player_identification_{csuf}.csv', dtype=str, keep_default_na=False)
        cand = {}
        for gname, p, c, sg in zip(cd['game_id'], cd['player_id'], cd['color'], cd['sgf_content']):
            cand.setdefault(p, {'B': [], 'W': []})[c].append(len(sgfs))
            sgfs.append(sg)
            colors.append(c)
            gid_names.append(gname)
        qd = pd.read_csv(f'tests/player_identification_{qsuf}.csv', dtype=str, keep_default_na=False)
        qs = []
        for _, r in qd.iterrows():
            q = {'B': [], 'W': []}
            for i in range(1, int(r['num_games']) + 1):
                q[r['color_%d' % i]].append(len(sgfs))
                sgfs.append(r['sgf_%d' % i])
                colors.append(r['color_%d' % i])
                gid_names.append('%s#%d' % (r['question_id'], i))
            qs.append((r['question_id'], q))
        pools.append((cand, qs, qsuf.startswith('test2')))
    LOC = np.full((len(sgfs), MAX_PLIES), -2, np.int16)
    COL = np.zeros((len(sgfs), MAX_PLIES), np.int8)
    for i, sg in enumerate(sgfs):
        LOC[i], COL[i] = parse_plies(sg)
    SGF = sgfs
    PAT.clear()
    RANKLP.clear()
    if rank_npz:
        rz = np.load(rank_npz, allow_pickle=True)
        name2lp = dict(zip(rz['ids'], rz['logp']))
        for g, nm in enumerate(gid_names):
            if nm in name2lp:
                RANKLP[g] = name2lp[nm]
        print('棋力：%d 盤有等級預測' % len(RANKLP), flush=True)
    EMB.clear()
    if emb_npz:
        ez = np.load(emb_npz, allow_pickle=True)
        name2e = dict(zip(ez['ids'], ez['emb'].astype(np.float32)))
        for g, nm in enumerate(gid_names):
            if nm in name2e:
                EMB[g] = name2e[nm]
        print('embedding：%d 盤' % len(EMB), flush=True)
    TEMB.clear()
    if trunk_npz:
        tz = np.load(trunk_npz, allow_pickle=True)
        name2t = dict(zip(tz['ids'], tz['emb'].astype(np.float32)))
        for g, nm in enumerate(gid_names):
            if nm in name2t:
                TEMB[g] = name2t[nm]
        print('主幹特徵：%d 盤' % len(TEMB), flush=True)
    TEMB2.clear()
    if trunk2_npz:
        tz = np.load(trunk2_npz, allow_pickle=True)
        name2t = dict(zip(tz['ids'], tz['emb'].astype(np.float32)))
        for g, nm in enumerate(gid_names):
            if nm in name2t:
                TEMB2[g] = name2t[nm]
        print('第二組主幹特徵：%d 盤' % len(TEMB2), flush=True)
    OEMB.clear()
    if opp_npz:
        oz = np.load(opp_npz, allow_pickle=True)
        name2o = dict(zip(oz['ids'], oz['emb'].astype(np.float32)))
        for g, nm in enumerate(gid_names):
            if nm in name2o and np.isfinite(name2o[nm]).all():
                OEMB[g] = name2o[nm]
        print('對手向量：%d 盤' % len(OEMB), flush=True)
    if any(f[0] in ('l', 'm') for c in cfgs.values() for f in c):
        ensure_patterns(range(len(sgfs)), colors)
    for cand, qs, is2 in pools:
        cfg = cfgs[is2]
        fams = [(make_family(f, K, idf).fit(cand), w) for f, K, idf, w in cfg]
        players = fams[0][0].players
        S = np.stack([sum(w * fm.score(q) for fm, w in fams) for _, q in qs])
        if is2 and norm2 != 'none':   # 候選池內正規化（只用同一個池的候選人，Q10）
            S = normalize(S, norm2, fams, cand, players)
        for (qid, _), s in zip(qs, S):
            rows.append([qid] + [players[i] for i in np.argsort(-s)[:5]])
    sub = pd.DataFrame(rows, columns=['question_id'] + ['top_%d' % k for k in range(1, 6)])
    sub.to_csv(out_path, index=False)
    print('寫出 %s（%d 列），設定 %s' % (out_path, len(sub), spec))


if __name__ == '__main__':
    if sys.argv[1] == 'eval':
        main_eval()
    elif sys.argv[1] == 'sweep':
        main_sweep(sys.argv[2:])
    elif sys.argv[1] == 'normval':
        main_norm_val(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif sys.argv[1] == 'sweepval':
        main_sweep_val(sys.argv[2], sys.argv[3:])
    elif sys.argv[1] == 'predict':
        main_predict(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'submission_player.csv',
                     sys.argv[4] if len(sys.argv) > 4 else None, sys.argv[5] if len(sys.argv) > 5 else None,
                     sys.argv[6] if len(sys.argv) > 6 else 'none', sys.argv[7] if len(sys.argv) > 7 else None)
