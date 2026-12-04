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

    if os.environ.get('TRUNK_RR'):     # C24：re-ranking（只挑 re-ranking 參數；家族權重固定）
        name = os.environ['TRUNK_RR']; wr, wt = float(os.environ.get('RR_WR', 0.4)), float(os.environ.get('RR_WT', 32))
        base_parts = [(fp, 1), (em, 20), (rc, wr), (T[name], wt)]
        Sq = [sum(w * p[j][0] for p, w in base_parts) for j in range(len(sims))]
        Sc = [sum(w * p[j][1] for p, w in base_parts) for j in range(len(sims))]
        def rerank(S, C, dba, qe, kr):
            S, C = S.copy(), C.copy()
            if dba:
                k, w = dba; C0 = C.copy(); np.fill_diagonal(C0, -np.inf); nb = np.argsort(-C0, 1)[:, :k]
                S = (S + w * S[:, nb].mean(2)) / (1 + w); C = (C + w * C[:, nb].mean(2)) / (1 + w)
            Z = csls(S, C)
            if qe:
                k, a = qe; top = np.argsort(-Z, 1)[:, :k]; Cn = C.copy(); np.fill_diagonal(Cn, np.diag(C))
                Z = Z + a * Cn[top].mean(1) * (Z.std(1, keepdims=True) / (Cn.std() + 1e-9))
            if kr:
                k1, gm = kr; tq = np.argsort(-Z, 1)[:, :k1]; tc = np.argsort(-Z, 0)[:k1, :]
                M = np.zeros_like(Z, bool); M[np.arange(len(Z))[:, None], tq] = True
                R = np.zeros_like(Z, bool); R[tc, np.arange(Z.shape[1])[None, :]] = True
                Z = Z + gm * (M & R) * Z.std(1, keepdims=True)
            return Z
        DB = [None] + [(k, w) for k in (1, 2, 3) for w in (0.5, 1.0)]
        QE = [None] + [(k, a) for k in (1, 2, 3) for a in (0.3, 0.6, 1.0)]
        KR = [None] + [(k, g_) for k in (3, 5, 10) for g_ in (0.25, 0.5, 1.0)]
        per = {}
        for dba in DB:
            for qe in QE:
                for kr in KR:
                    per[(dba, qe, kr)] = np.concatenate([topk(rerank(Sq[j], Sc[j], dba, qe, kr), truth[j]) for j in range(len(sims))])
        base = per[(None, None, None)].mean(); c = cv(per, list(per))
        bk = max(per, key=lambda k: per[k].mean())
        print('C24 re-ranking（%s，w_r %g、w_t %g）：不重排 %.4f｜交叉驗證 %.4f（%+.4f）｜全體最佳 %s %.4f（1/2/3/5 盤 %s）' % (
            name, wr, wt, base, c, c - base, bk, per[bk].mean(), by_n(per[bk])), flush=True)
        for lab, sel in (('只 DBA', lambda k: k[1] is None and k[2] is None), ('只 QE', lambda k: k[0] is None and k[2] is None), ('只 k-reciprocal', lambda k: k[0] is None and k[1] is None)):
            ks = [k for k in per if sel(k)]; b2 = max(ks, key=lambda k: per[k].mean()); print('  %s 最佳 %s %.4f' % (lab, b2, per[b2].mean()), flush=True)
        json.dump({'base': float(base), 'cv': c, 'best': str(bk), 'best_score': float(per[bk].mean()),
                   'cv_picks_note': 'cv 用兩半各自挑'}, open('logs/c24_rr_%s.json' % name, 'w'), ensure_ascii=False, indent=1)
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
