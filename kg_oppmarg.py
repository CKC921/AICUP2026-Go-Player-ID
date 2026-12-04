"""競賽二 B1：每盤對手等級邊際化（規則見 EXPERIMENTS.md 11/21，看結果前寫定）。
  python kg_oppmarg.py   → logs/kg_oppmarg.json（通過才寫 submission_rank_kgB1.csv）
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
D = np.arange(-3, 4)
z_ = lambda n: np.zeros((n, 0))


def raw(t_paths, o_paths, csvs):
    T, O = {}, {}
    for p in t_paths:
        d = np.load(p, allow_pickle=True); T.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    for p in o_paths:
        d = np.load(p, allow_pickle=True); O.update({k: (s, c) for k, s, c in zip(d['ids'], d['sums'], d['cnts'])})
    g = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True) if csvs else None
    keys = list(g['key']) if g is not None else [k for k in T if k in O]
    if g is not None:
        g = g[g['key'].isin(T) & g['key'].isin(O)].reset_index(drop=True); keys = list(g['key'])
    st = lambda D_, i: np.stack([D_[k][i] for k in keys]).astype(np.float64)
    return st(T, 0), st(T, 1), st(O, 0), st(O, 1), g, keys


def em_pi(So_tot, y, it=200):
    pi = np.full(len(D), 1 / len(D))
    idx = y[:, None] + D[None]; ok = (idx >= 0) & (idx <= 9)
    S = np.where(ok, So_tot[np.arange(len(y))[:, None], idx.clip(0, 9)], -np.inf)
    for _ in range(it):
        a = np.log(pi)[None] + S; a -= a.max(1, keepdims=True); r = np.exp(a); r /= r.sum(1, keepdims=True)
        pi = r.mean(0) + 1e-12; pi /= pi.sum()
    return pi


def shift_opp(os_, pi):
    """(G, 10, 3) 對手分階段總和 → 軟位移後的有效對手證據（同形狀）。"""
    tot = os_.sum(2)
    out = np.zeros_like(os_)
    for k in range(10):
        idx = k + D; ok = (idx >= 0) & (idx <= 9)
        a = np.log(pi[ok])[None] + tot[:, idx[ok]]; a -= a.max(1, keepdims=True); w = np.exp(a); w /= w.sum(1, keepdims=True)
        out[:, k, :] = np.einsum('gd,gdp->gp', w, os_[:, idx[ok], :])
    return out


def main():
    ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    y = tr['rank'].map(L.index).values
    m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(y)), y)
    pi = em_pi(os_.sum(2), y)
    print('π(δ)，δ = 對手 − 目標（−3…+3）：%s' % ' '.join('%.3f' % x for x in pi), flush=True)
    hts, htc, hos, hoc, hg, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                                    ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hy = hg['rank'].map(L.index).values
    G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hy)))
    GB = m3.game_logp(merged_feat(hts, htc, shift_opp(hos, pi), hoc), z_(len(hy)))
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs]); P = np.array([p for p, _, _ in qs])
    sc = lambda G: rank_score(expected_score_decision(np.stack([G[i].mean(0) for _, _, i in qs]) * 4), Y)
    s3, sB = sc(G3), sc(GB); d = sB - s3
    up = np.unique(P); pidx = {p: np.where(P == p)[0] for p in up}
    rng = np.random.default_rng(0); B = [np.concatenate([pidx[p] for p in rng.choice(up, len(up))]) for _ in range(1000)]
    bs = np.array([d[b].mean() for b in B]); lo, hi = np.percentile(bs, [2.5, 97.5])
    sig = []
    for c in range(10):
        v = [d[b][Y[b] == c].mean() for b in B if (Y[b] == c).any()]
        if np.percentile(v, 97.5) < 0:
            sig.append(L[c])
    print('holdout %d 題：kg3 %.4f → B1 %.4f（%+.4f，%+.4f～%+.4f）｜5/10/15/20 盤 %s' % (
        len(Y), s3.mean(), sB.mean(), d.mean(), lo, hi, ' '.join('%+.4f' % d[ns == n].mean() for n in (5, 10, 15, 20))), flush=True)
    print('  各等級差距：%s｜顯著退步：%s' % (' '.join('%s %+.3f' % (L[c], d[Y == c].mean()) for c in range(10)), '、'.join(sig) or '無'), flush=True)
    ok = d.mean() >= 0.03 and not sig
    # 只報告：測試題
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True); o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    oi = {k: i for i, k in enumerate(o['ids'])}; keys = [k for k in t['ids'] if k in oi]
    ti = {k: i for i, k in enumerate(t['ids'])}
    tts = t['sums'][[ti[k] for k in keys]].astype(np.float64); ttc = t['cnts'][[ti[k] for k in keys]].astype(np.float64)
    tos = o['sums'][[oi[k] for k in keys]].astype(np.float64); toc = o['cnts'][[oi[k] for k in keys]].astype(np.float64)
    T3 = m3.game_logp(merged_feat(tts, ttc, tos, toc), z_(len(keys))); TB = m3.game_logp(merged_feat(tts, ttc, shift_opp(tos, pi), toc), z_(len(keys)))
    qid = np.array([k.split('#')[0] for k in keys]); uq = list(dict.fromkeys(qid))
    agg = lambda G: expected_score_decision(np.stack([G[qid == q].mean(0) for q in uq]) * 4)
    p3, pB = agg(T3), agg(TB)
    k3 = pd.read_csv('submission_rank_kg3.csv').set_index('question_id')['pred_rank'].map(L.index)
    same = (p3 == k3.loc[uq].values).mean()
    print('測試題（只報告）：重算的 kg3 和 submission_rank_kg3 一致 %.3f；B1 和 kg3 不同 %d / %d（往高 %d、往低 %d）' % (
        same, (pB != p3).sum(), len(uq), (pB > p3).sum(), (pB < p3).sum()), flush=True)
    print('→ %s' % ('通過（holdout ≥ +0.03、沒有等級顯著退步）' if ok else '沒通過'), flush=True)
    json.dump({'pi': pi.tolist(), 'kg3': float(s3.mean()), 'B1': float(sB.mean()), 'gain': float(d.mean()), 'ci': [float(lo), float(hi)],
               'sig_bad': sig, 'test_changed': int((pB != p3).sum()), 'pass': bool(ok)}, open('logs/kg_oppmarg.json', 'w'), ensure_ascii=False, indent=1)
    if ok:
        sub = pd.DataFrame({'question_id': uq, 'pred_rank': [L[i] for i in pB]})
        sub = sub.set_index('question_id').loc[pd.read_csv('submission_rank_kg3.csv')['question_id']].reset_index()
        sub.to_csv('submission_rank_kgB1.csv', index=False)
        print(subprocess.run([sys.executable, 'validate_submission.py', 'rank', 'submission_rank_kgB1.csv'], capture_output=True, text=True).stdout)


if __name__ == '__main__':
    main()
