"""競賽二：對手的「已知等級估計」（soft kNN 比對 7,607 位訓練玩家）→ kg3（Kai 11/20 規則，事先定好）。

每盤對手的嵌入 → 和訓練玩家代表向量的餘弦，取前 10 名，權重 ∝ exp((相似度 − 最高) / 0.02) → 對手的期望等級。
每盤特徵 = [kNN 對手期望等級、最高相似度、兩者相乘]。
  A. 加進 kg3 校正模型（第一批 8,000 盤訓練，特徵用 train8k 的對手一方），holdout 評一次
  B. late fusion：只用 kNN 特徵的分類器，題目層級 kg3 + λ·B，λ 按玩家兩半交叉驗證
採用條件：holdout 整體 ≥ +0.02，且沒有任何等級「顯著退步」（按玩家 bootstrap 1,000 次，95% 區間整個 < 0）；A、B 都過取分數高的
相似度版本：H（H2d64）；最好的結果在 +0.01～+0.02 時補試一次 HL（H2d64 + L7607c-32 平均），門檻相同
通過 → submission_rank_kg8.csv（kg3 最終版校正資料 + 同樣做法）+ validate，不上傳
  python kg_oppknn.py   → logs/kg_oppknn.json
"""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from kg_check_n import load
from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_predict import load as kload
from rank_v2 import expected_score_decision, rank_score
from trunk_embed import build, unit

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
z_ = lambda n: np.zeros((n, 0))
K, TAU = 10, 0.02
LAMBDAS = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
flip = lambda cs: ['W' if c == 'B' else 'B' for c in cs]


def lda_parts():
    """L7607c-32：(b) 7,607 人、先減黑白平均、LDA-32（和 T2 一樣）。回傳 (轉換函式, 訓練玩家代表向量 dict)。"""
    from trunk_id_check import Transform
    from trunk_mixed_check import color_center, load_feats
    Tp = load_feats('logs/kg_trunk_trainpl.npz')
    trp = pd.read_csv('rank-packed/kg_trunk_trainpl_games.csv'); trp = trp[trp['key'].isin(Tp)]
    Xc, means = color_center(np.stack([Tp[k] for k in trp['key']]), trp['color'].values)
    tf = Transform('lda', 32).fit(Xc, trp['player_id'].values)
    T2 = load_feats('logs/kg_trunk_trainpl2.npz')
    tr2 = pd.read_csv('rank-packed/kg_trunk_trainpl2_games.csv'); tr2 = tr2[tr2['key'].isin(T2)]
    allg = pd.concat([trp, tr2]); allf = {**Tp, **T2}
    Z = unit(tf(color_center(np.stack([allf[k] for k in allg['key']]), allg['color'].values, means)[0]))
    reps = {p: unit(Z[ix].mean(0)) for p, ix in allg.reset_index(drop=True).groupby('player_id').indices.items()}
    return (lambda X, cols: unit(tf(color_center(X, np.array(cols), means)[0]))), reps


def main():
    embed, rp, R = build()
    meta = pd.read_csv('rank-packed/meta.csv', usecols=['player_id', 'rank']).drop_duplicates('player_id')
    prank = dict(zip(meta['player_id'], meta['rank'].map(L.index)))
    rr = np.array([prank[p] for p in rp], np.float32)
    LT, LR = None, None

    def knn_feats(keys, colors, dirs, npz, mode):
        S = unit(embed(keys, colors, dirs)) @ R.T
        if mode == 'HL':
            z = np.load(npz, allow_pickle=True); fz = dict(zip(z['ids'], z['feat'][:, :384].astype(np.float32)))
            X = np.stack([fz.get(k, np.zeros(384, np.float32)) for k in keys])
            S = (np.nan_to_num(S) + LT(X, colors) @ LR.T) / 2
        top = np.argsort(-np.nan_to_num(S, nan=-2), 1)[:, :K]
        st = np.take_along_axis(S, top, 1)
        w = np.exp((st - st[:, :1]) / TAU); w /= w.sum(1, keepdims=True)
        er = (w * rr[top]).sum(1); s1 = st[:, 0]
        F = np.stack([er, s1, er * s1], 1).astype(np.float32)
        bad = ~np.isfinite(F).all(1); F[bad] = np.nanmean(F[~bad], 0)
        return F
    Xt, _, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    m3 = Fusion(use_cnn=False).fit(Xt, z_(len(y)), y)
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); qp = np.array([p for p, _, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs])
    gm = lambda A: np.stack([A[i].mean(0) for _, _, i in qs])
    M3 = gm(m3.game_logp(hXm, z_(len(hy)))); s3 = rank_score(expected_score_decision(M3 * 4), Y)
    up = np.unique(qp); idx = {p: np.where(qp == p)[0] for p in up}

    def judge(name, d):
        rng = np.random.default_rng(0)
        boots = np.zeros((1000, 10)); bo = np.zeros(1000)
        for b in range(1000):
            ii = np.concatenate([idx[p] for p in rng.choice(up, len(up))])
            bo[b] = d[ii].mean()
            for k in range(10):
                m = Y[ii] == k; boots[b, k] = d[ii][m].mean() if m.any() else 0
        lo, hi = np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)
        sig = [L[k] for k in range(10) if hi[k] < 0]
        pn = [float(d[ns == n].mean()) for n in (5, 10, 15, 20)]
        ok = d.mean() >= 0.02 and not sig
        print('%s：整體 %+.4f（%+.4f～%+.4f）｜5/10/15/20 盤 %s｜顯著退步 %s → %s' % (
            name, d.mean(), np.percentile(bo, 2.5), np.percentile(bo, 97.5), ' '.join('%+.4f' % x for x in pn),
            '、'.join(sig) if sig else '無', '通過' if ok else '沒通過'), flush=True)
        print('    各等級 %s' % '  '.join('%s %+.3f（%+.3f～%+.3f）' % (L[k], d[Y == k].mean(), lo[k], hi[k]) for k in range(10)), flush=True)
        return {'gain': float(d.mean()), 'per_n': pn, 'per_level': [float(d[Y == k].mean()) for k in range(10)],
                'ci_lo': lo.tolist(), 'ci_hi': hi.tolist(), 'sig_bad': sig, 'pass': bool(ok)}
    res = {}
    for mode in ('H', 'HL'):
        if mode == 'HL':
            best = max(v['gain'] for k, v in res.items() if k.startswith('H_') and not k.endswith('_feats'))
            if not (0.01 <= best < 0.02):
                print('\nH 版最好 %+.4f，不在 +0.01～+0.02 → 不補試 HL' % best, flush=True)
                break
            print('\nH 版最好 %+.4f 在 +0.01～+0.02 → 補試一次 HL（H2d64 + L7607c-32 平均相似度）' % best, flush=True)
            LT, LR_ = lda_parts()
            LR = np.stack([LR_[p] for p in rp])
        Ftr = knn_feats(list(g['key']), flip(g['color']), ['logs/trunk_moves_train8k_opp'], 'logs/kg_trunk_train8k_opp.npz', mode)
        Fh = knn_feats(list(hg['key']), flip(hg['color']), ['logs/trunk_moves_holdout_opp'], 'logs/kg_trunk_holdout_opp.npz', mode)
        rk = lambda a: pd.Series(a).rank().values
        print('\n[%s] kNN 對手期望等級和目標真實等級的 Spearman：第一批 %.3f、holdout %.3f' % (
            mode, np.corrcoef(rk(Ftr[:, 0]), rk(y))[0, 1], np.corrcoef(rk(Fh[:, 0]), rk(hy))[0, 1]), flush=True)
        mA = Fusion(use_cnn=False).fit(np.concatenate([Xt, Ftr], 1), z_(len(y)), y)
        sA = rank_score(expected_score_decision(gm(mA.game_logp(np.concatenate([hXm, Fh], 1), z_(len(hy)))) * 4), Y)
        res['%s_A' % mode] = judge('[%s] A. 加進校正模型' % mode, sA - s3)
        mB = Fusion(use_cnn=False).fit(Ftr, z_(len(y)), y)
        MB = gm(mB.game_logp(Fh, z_(len(hy))))
        per = {l: rank_score(expected_score_decision((M3 + l * MB) * 4), Y) for l in LAMBDAS}
        cvs = np.zeros(len(qs)); picks = []
        for rep in range(5):
            half = set(np.random.default_rng(1300 + rep).choice(up, len(up) // 2, replace=False))
            m = np.array([p in half for p in qp])
            for a in (m, ~m):
                l = max(LAMBDAS, key=lambda l: per[l][a].mean()); picks.append(l); cvs[~a] += per[l][~a] / 5
        print('[%s] B 挑到的 λ：%s' % (mode, picks), flush=True)
        res['%s_B' % mode] = judge('[%s] B. late fusion（交叉驗證）' % mode, cvs - s3)
        res['%s_B' % mode]['lambda'] = float(max(LAMBDAS, key=lambda l: per[l].mean()))
        res['%s_feats' % mode] = (Ftr, Fh)
    passed = [k for k in res if not k.endswith('_feats') and res[k]['pass']]
    adopt = max(passed, key=lambda k: res[k]['gain']) if passed else None
    print('\n結論：%s' % ('採用 ' + adopt + ' → 做 kg8' if adopt else '都沒通過 → 競賽二維持 kg3'), flush=True)
    out = {k: v for k, v in res.items() if not k.endswith('_feats')}; out['adopt'] = adopt
    if adopt:
        mode, kind = adopt.split('_')
        Ftr, Fh = res['%s_feats' % mode]
        tid = []
        for sp in ('public', 'private'):
            t = pd.read_csv(f'tests/rank_prediction_test_{sp}.csv', dtype=str, keep_default_na=False)
            for _, r in t.iterrows():
                tid += [('%s#%d' % (r['question_id'], i), r['color_%d' % i]) for i in range(1, int(r['num_games']) + 1)]
        tz = np.load('logs/kg_rank_test.npz', allow_pickle=True)
        tcol = dict(tid)
        Ft = knn_feats(list(tz['ids']), flip([tcol[k] for k in tz['ids']]), ['logs/trunk_moves_ranktest_opp'], 'logs/kg_trunk_ranktest_opp.npz', mode)
        parts = [kload('logs/kg_train8k.npz', 'rank-packed/kg_train_games.csv'), kload('logs/kg_holdout.npz', 'rank-packed/kg_holdout_games.csv'),
                 kload('logs/kg_holdout_ext.npz', 'rank-packed/kg_holdout_ext_games.csv')]
        Xa = np.concatenate([p[0] for p in parts]); ga = pd.concat([p[1] for p in parts]); ya = ga['rank'].map(L.index).values
        fmap = {**dict(zip(g['key'], Ftr)), **dict(zip(hg['key'], Fh))}
        Fa = np.stack([fmap[k] for k in ga['key']])
        o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True); oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in tz['ids']]
        tX = kg_features(tz['sums'] + o['sums'][ii], tz['cnts'] + o['cnts'][ii]); tX[:, -3:] = np.log1p(tz['cnts'])
        fa = Fusion(use_cnn=False).fit(Xa, z_(len(ya)), ya)
        base_g = fa.game_logp(tX, z_(len(tX)))
        if kind == 'A':
            new_g = Fusion(use_cnn=False).fit(np.concatenate([Xa, Fa], 1), z_(len(ya)), ya).game_logp(np.concatenate([tX, Ft], 1), z_(len(tX)))
        else:
            new_g = base_g + res['%s_B' % mode]['lambda'] * Fusion(use_cnn=False).fit(Fa, z_(len(ya)), ya).game_logp(Ft, z_(len(Ft)))
        qid = np.array([i.split('#')[0] for i in tz['ids']])
        k3 = pd.read_csv('submission_rank_kg3.csv').set_index('question_id')['pred_rank']
        rows, bb, nn_, sp_ = [], [], [], []
        for sp in ('public', 'private'):
            for q in pd.read_csv(f'tests/rank_prediction_test_{sp}.csv', usecols=['question_id'])['question_id']:
                m = qid == q
                b = expected_score_decision(base_g[m].mean(0, keepdims=True) * 4)[0]; assert L[b] == k3[q]
                n = expected_score_decision(new_g[m].mean(0, keepdims=True) * 4)[0]
                rows.append([q, L[n]]); bb.append(b); nn_.append(n); sp_.append(sp)
        pd.DataFrame(rows, columns=['question_id', 'pred_rank']).to_csv('submission_rank_kg8.csv', index=False)
        bb, nn_, sp_ = np.array(bb), np.array(nn_), np.array(sp_); ch = bb != nn_
        moves = pd.Series(['%s→%s' % (L[a], L[b]) for a, b in zip(bb[ch], nn_[ch])]).value_counts()
        print('kg8（%s）和 kg3 不同 %d / 800（public %d、private %d；往高 %d、往低 %d）' % (
            adopt, ch.sum(), (ch & (sp_ == 'public')).sum(), (ch & (sp_ == 'private')).sum(), (nn_ > bb).sum(), (nn_ < bb).sum()), flush=True)
        print('改動分布：%s' % '、'.join('%s %d' % (k, v) for k, v in moves.items()), flush=True)
        v = subprocess.run([sys.executable, 'validate_submission.py', 'rank', 'submission_rank_kg8.csv'], capture_output=True, text=True).stdout
        print(v, flush=True); open('logs/submission_rank_kg8_validate.txt', 'w').write(v)
        out.update({'changed': int(ch.sum()), 'moves': moves.to_dict()})
    json.dump(out, open('logs/kg_oppknn.json', 'w'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
