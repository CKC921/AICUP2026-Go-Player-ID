"""主幹特徵認人模型的共用評估器（CPU，黑白混合模擬，和 trunk_mixed_check.py 同一批題目）。

給一組或多組「混合 holdout 每盤向量」（npz：ids、emb），報告：
  單獨分數；加進現行組合（指紋 + A3+A4+A6+A7+A8 e:20 + CNN r5:w_r + CSLS）的交叉驗證增益；
  以及「取代 L7607c-32」和「和 L7607c-32 一起用」的增益。對照組固定是 L7607c-32 合併（T2 用的）。
  python trunk_eval.py 名稱=路徑.npz [名稱=路徑.npz ...]   → logs/trunk_eval_<名稱…>.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import player_fp2 as F
from emb_cv import csls, load_set, topk
from trunk_id_check import Transform
from trunk_mixed_check import color_center, load_feats, make_sims

WT = (0, 1, 2, 4, 8)
WR = (0.1, 0.2, 0.4)
W0 = (1, 2, 4)      # L7607c-32 的權重
import os as _os
if _os.environ.get('TRUNK_EVAL_WT'):   # 放寬格點：TRUNK_EVAL_WT=0,2,4,8,12,16,24
    WT = tuple(float(x) for x in _os.environ['TRUNK_EVAL_WT'].split(','))
if _os.environ.get('TRUNK_EVAL_W0'):
    W0 = tuple(float(x) for x in _os.environ['TRUNK_EVAL_W0'].split(','))


def l7607c32(keys, colors):
    """T2 用的轉換：(b) 7,607 人、先減黑白平均、LDA-32。"""
    Tp = load_feats('logs/kg_trunk_trainpl.npz')
    trp = pd.read_csv('rank-packed/kg_trunk_trainpl_games.csv'); trp = trp[trp['key'].isin(Tp)]
    Xc, means = color_center(np.stack([Tp[k] for k in trp['key']]), trp['color'].values)
    tf = Transform('lda', 32).fit(Xc, trp['player_id'].values)
    Th = load_feats('logs/kg_trunk_holdout_mixed.npz')
    Hc, _ = color_center(np.stack([Th[k] for k in keys]), np.array(colors), means)
    return dict(zip(keys, tf(Hc)))


def main(specs):
    g = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv')
    color = dict(zip(g['key'], g['color']))
    sims = make_sims(g)
    qplayer = np.concatenate([[p for p, _, _ in qs] for _, qs in sims])
    qn = np.concatenate([[n for _, n, _ in qs] for _, qs in sims])
    up = np.unique(qplayer)
    halves = [np.array([p in set(np.random.default_rng(1400 + r).choice(up, len(up) // 2, replace=False)) for p in qplayer])
              for r in range(5)]
    vecs = {'L7607c-32': l7607c32(list(g['key']), list(g['color']))}
    for name, path in specs:
        if '{s}' in path:       # 每個模擬 seed 用自己的向量（候選池微調：seed s 的 head 只看過 seed s 的候選棋局）
            vecs[name] = []
            for s_ in range(len(sims)):
                z = np.load(path.replace('{s}', str(s_)), allow_pickle=True)
                vecs[name].append(dict(zip(z['ids'], z['emb'].astype(np.float32))))
            continue
        z = np.load(path, allow_pickle=True)
        vecs[name] = dict(zip(z['ids'], z['emb'].astype(np.float32)))
    unit = lambda v: v / (np.linalg.norm(v) + 1e-9)

    def tmats(V):
        out = []
        for j, (cand, qs) in enumerate(sims):
            Vj = V[j] if isinstance(V, list) else V
            players = sorted(cand)
            pv = lambda ks, V=Vj: unit(np.mean([V[k] for k in ks], 0))
            Pm = np.stack([pv(cand[p]) for p in players])
            out.append((np.stack([Pm @ pv(q) for _, _, q in qs]), Pm @ Pm.T))
        return out
    T = {k: tmats(v) for k, v in vecs.items()}
    d = F.load()
    gid = dict(zip(d['key'], d['moves']))
    ens = os.environ.get('TRUNK_EVAL_ENS') or '+'.join(open('logs/emb_best.txt').read().split())
    k2e = load_set(ens)
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    vr = np.where(meta['player_id'].isin(valp).values)[0]
    cnn = dict(zip(meta['key'].values[vr], np.load('runs/E4_hd/val_logp.npy')))
    global WR
    if os.environ.get('TRUNK_EVAL_KG'):      # 棋力過濾改用 KataGo（D 的做法），權重範圍也改
        from d_check_mixed import kg_logp
        cnn = kg_logp(g)
        WR = tuple(float(x) for x in os.environ.get('TRUNK_EVAL_WR', '0.4,0.8,1.2,1.6').split(','))
        print('棋力過濾：KataGo Human SL（混合 holdout %d 盤）' % len(cnn), flush=True)
    hk = list(g['key'])
    for k in hk:
        F.EMB[gid[k]] = k2e[k]
        F.RANKLP[gid[k]] = cnn[k]
    F.ensure_patterns([gid[k] for k in hk], d['color'].tolist())
    to2 = lambda ks: {'B': [gid[k] for k in ks if color[k] == 'B'], 'W': [gid[k] for k in ks if color[k] == 'W']}

    def mats(cfg_text):
        cfg = F.parse_cfg(cfg_text)
        out = []
        for cand, qs in sims:
            c2 = {p: to2(ks) for p, ks in cand.items()}
            fams, players, S, truth = F.score_matrix(cfg, c2, [(p, n, to2(ks)) for p, n, ks in qs])
            out.append((S, np.stack([sum(w * f.score(c2[p]) for f, w in fams) for p in players]), truth))
        return out
    fp, em, rc = mats('h20i:1,p5i:2,mi:4'), mats('e:1'), mats('r5:1')
    truth = [t for _, _, t in fp]

    def score(parts):
        return np.concatenate([topk(csls(sum(w * p[j][0] for p, w in parts), sum(w * p[j][1] for p, w in parts)), truth[j])
                               for j in range(len(sims))])

    def cv(per, cands):
        out = []
        for m in halves:
            tot = 0
            for a in (m, ~m):
                b = max(cands, key=lambda c: per[c][a].mean())
                tot += per[b][~a].sum()
            out.append(tot / len(qplayer))
        return float(np.mean(out))
    by_n = lambda sc: ' '.join('%.3f' % sc[qn == n].mean() for n in (1, 2, 3, 5))

    if os.environ.get('C25'):     # 最終組合：前向貪婪選模型 + 重挑權重，巢狀交叉驗證
        names = [n for n in T if n not in ('L7607c-32', 'RANKB23')]
        nS = len(sims); J = range(nS)
        RK = T['RANKB23']
        def ens_mats(sel, beta):
            Q = [(sum(T[m][j][0] for m in sel) / len(sel) + beta * RK[j][0]) / (1 + beta) for j in J]
            C = [(sum(T[m][j][1] for m in sel) / len(sel) + beta * RK[j][1]) / (1 + beta) for j in J]
            return Q, C
        def sc(sel, wr, wt, we, wf, beta):
            Q, C = ens_mats(sel, beta)
            return np.concatenate([topk(csls(wf * fp[j][0] + we * em[j][0] + wr * rc[j][0] + wt * Q[j], wf * fp[j][1] + we * em[j][1] + wr * rc[j][1] + wt * C[j]), truth[j]) for j in J])
        W0_ = (0.4, 32.0, 20.0, 1.0, 0.1)
        WG = [(wr, wt, we, wf, b) for wr in (0.2, 0.4, 0.8, 1.6) for wt in (16.0, 24.0, 32.0, 48.0) for we in (10.0, 20.0, 30.0) for wf in (0.5, 1.0, 1.5) for b in (0.05, 0.1, 0.15)]
        cache = {}
        def S(sel, w):
            k = (tuple(sorted(sel)), w)
            if k not in cache: cache[k] = sc(sel, *w)
            return cache[k]
        def greedy(mask, maxk=12):
            sel = []; best = -1
            while len(sel) < maxk:
                cand = [(S(sel + [m], W0_)[mask].mean(), m) for m in names if m not in sel]
                v, m = max(cand)
                if v <= best + 1e-4: break
                sel.append(m); best = v
            w = max(WG, key=lambda w: S(sel, w)[mask].mean())
            return sel, w
        outs = []
        for r, m in enumerate(halves):
            tot = 0
            for a in (m, ~m):
                sel, w = greedy(a); tot += S(sel, w)[~a].sum()
                print('  split %d：選 %s 權重 %s → 另一半 %.4f' % (r, sel, w, S(sel, w)[~a].mean()), flush=True)
            outs.append(tot / len(qplayer))
        ncv = float(np.mean(outs))
        allm = np.ones(len(qplayer), bool); sel, w = greedy(allm)
        print('C25 巢狀交叉驗證 %.4f｜全部資料挑：%s 權重 %s 分數 %.4f' % (ncv, sel, w, S(sel, w).mean()), flush=True)
        json.dump({'nested_cv': ncv, 'sel': sel, 'w': list(w), 'full': float(S(sel, w).mean())}, open(os.environ.get('C25_OUT', 'logs/c25.json'), 'w'), ensure_ascii=False, indent=1)
        return
    res = {'alone': {}}
    for k in T:
        s = score([(T[k], 1)])
        res['alone'][k] = float(s.mean())
        print('單獨 %-16s %.4f | 1/2/3/5 盤 %s' % (k, s.mean(), by_n(s)), flush=True)
    base_parts = lambda wr: [(fp, 1), (em, 20), (rc, wr)]
    per = {}
    for wr in WR:
        per[('base', wr, 0, 0)] = score(base_parts(wr))
        for k in T:
            for wt in WT[1:]:
                per[(k, wr, wt, 0)] = score(base_parts(wr) + [(T[k], wt)])
                if k != 'L7607c-32':
                    for w0 in W0:     # 和 L7607c-32 一起用
                        per[(k + '+L7607c-32', wr, wt, w0)] = score(base_parts(wr) + [(T[k], wt), (T['L7607c-32'], w0)])
    base = cv(per, [c for c in per if c[0] == 'base'])
    ref = cv(per, [c for c in per if c[0] in ('base', 'L7607c-32')])
    res['base_cv'], res['ref_cv'] = base, ref
    print('\n現行組合（不含主幹特徵）%.4f；+ L7607c-32（T2）%.4f（%+.4f）' % (base, ref, ref - base), flush=True)
    for k in [c for c in {c[0] for c in per} if c not in ('base', 'L7607c-32')]:
        c = cv(per, [x for x in per if x[0] in ('base', k)])
        bk = max([x for x in per if x[0] == k], key=lambda x: per[x].mean())
        res[k] = {'cv': c, 'gain_vs_base': c - base, 'gain_vs_T2': c - ref, 'best': list(bk[1:])}
        print('  + %-28s 交叉驗證 %.4f（比不含 %+.4f、比 T2 %+.4f）| 全體最佳 w_r=%s w_t=%s w_L=%s' % (
            k, c, c - base, c - ref, *bk[1:]), flush=True)
    # 模擬上 top_1 和 T2 設定（L7607c-32、全體最佳權重）相比的變動比例 → 和測試題的實際變動對照
    def top1(parts):
        return np.concatenate([np.argmax(csls(sum(w * p[j][0] for p, w in parts), sum(w * p[j][1] for p, w in parts)), 1)
                               for j in range(len(sims))])
    tt = np.concatenate(truth)
    rk = max([x for x in per if x[0] == 'L7607c-32'], key=lambda x: per[x].mean())
    a = top1(base_parts(rk[1]) + [(T['L7607c-32'], rk[2])])
    for k in [c for c in res if isinstance(res[c], dict) and 'best' in res[c]]:
        wr, wt, w0 = res[k]['best']
        name = k.split('+')[0]
        parts = base_parts(wr) + [(T[name], wt)] + ([(T['L7607c-32'], w0)] if w0 else [])
        b = top1(parts)
        res[k]['sim_top1_change_vs_T2'] = float((a != b).mean())
        print('  %-28s 模擬 top_1 和 T2 設定不同 %.3f（T2 對新錯 %.3f、T2 錯新對 %.3f）' % (
            k, (a != b).mean(), ((a == tt) & (b != tt)).mean(), ((a != tt) & (b == tt)).mean()), flush=True)
    if os.environ.get('TRUNK_EVAL_CMP'):     # 例：HL64:0.8,8,0;H2d64:0.8,8,1 → 兩組設定在模擬上 top_1 不同的比例
        tops = []
        for spec in os.environ['TRUNK_EVAL_CMP'].split(';'):
            nm, w = spec.split(':'); wr, wt, w0 = (float(x) for x in w.split(','))
            tops.append(top1(base_parts(wr) + [(T[nm], wt)] + ([(T['L7607c-32'], w0)] if w0 else [])))
        a_, b_ = tops
        res['cmp'] = {'spec': os.environ['TRUNK_EVAL_CMP'], 'diff': float((a_ != b_).mean()),
                      'diff_by_n': [float((a_ != b_)[qn == n].mean()) for n in (1, 2, 3, 5)]}
        print('模擬 top_1 不同（%s）：%.3f｜1/2/3/5 盤 %s' % (res['cmp']['spec'], res['cmp']['diff'],
              ' '.join('%.3f' % x for x in res['cmp']['diff_by_n'])), flush=True)
    out = 'logs/trunk_eval_%s%s%s.json' % ('_'.join(n for n, _ in specs), '_kg' if os.environ.get('TRUNK_EVAL_KG') else '',
                                          ('_' + os.environ['TRUNK_EVAL_ENS'].replace('+', '') if os.environ.get('TRUNK_EVAL_ENS') else '') + os.environ.get('TRUNK_EVAL_SUFFIX', ''))
    json.dump(res, open(os.environ.get('TRUNK_EVAL_OUT', out), 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main([a.split('=', 1) for a in sys.argv[1:]])
