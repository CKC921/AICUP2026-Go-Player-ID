"""競賽二 B9：RL（落子點等級 head）加入對手落子證據（規則見 EXPERIMENTS.md 11/22，看結果前寫定）。
  python kg_rlm.py → logs/kg_rlm.json；通過才寫 logs/rank_head_RLm_test.npz 並呼叫 kg_rl_submit.py RLm λ
"""
import glob
import json
import os
import subprocess
import sys

os.environ['TRUNK_LOCAL'] = '1'
import numpy as np
import pandas as pd
import torch

from kg_fusion import Fusion, kg_features
from kg_fusion_n import questions
from kg_oppmarg import raw
from kg_predict4 import merged_feat
from rank_v2 import expected_score_decision, rank_score
from trunk_head import load_moves_any, local_color_mean
from trunk_rank_head import RankHead

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
LAM = (0.05, 0.1, 0.2, 0.3, 0.5)
z_ = lambda n: np.zeros((n, 0))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SETS = [('logs/kg_trunk_trainpl%s.npz' % n, 'rank-packed/kg_trunk_trainpl%s_games.csv' % n) for n in ('', '2', '3', '4')]


def build():
    feats, rows = {}, []
    for npz, csv in SETS:
        z = np.load(npz, allow_pickle=True); feats.update(zip(z['ids'], z['feat'][:, :384].astype(np.float32))); rows.append(pd.read_csv(csv))
    g = pd.concat(rows, ignore_index=True); g = g[g['key'].isin(feats)].drop_duplicates('key')
    X = np.stack([feats[k] for k in g['key']]); col = g['color'].values; lm = local_color_mean([a for a, _ in SETS], [b for _, b in SETS])
    cm = {c: torch.from_numpy(np.concatenate([X[col == c].mean(0), lm[c]])) for c in 'BW'}
    sd = [np.concatenate([np.load(f, allow_pickle=True)['vecs'][::10] for f in sorted(glob.glob(d + '/shard_*.npz'))[:20]]).astype(np.float32).std(0)
          for d in ('logs/trunk_moves_trainpl', 'logs/trunk_moves_trainpl_loc')]
    msd = torch.from_numpy(np.concatenate(sd) + 1e-6)
    m = RankHead(d=json.load(open('runs-trunk/RL_args.json'))['d'], din=768).to(DEV)
    m.load_state_dict(torch.load('runs-trunk/RL_best.pth', map_location=DEV)); m.eval()

    @torch.no_grad()
    def logp(keys, colors, dirs, bs=256):
        MV, MI = load_moves_any(dirs, keys)
        out = np.full((len(keys), 10), np.nan, np.float32)
        ok = [i for i, k in enumerate(keys) if k in MI and MI[k][1] > MI[k][0]]
        for s in range(0, len(ok), bs):
            rr = ok[s:s + bs]; Lm = min(256, max(MI[keys[r]][1] - MI[keys[r]][0] for r in rr))
            x = torch.zeros(len(rr), Lm, 768); mk = torch.zeros(len(rr), Lm, dtype=torch.bool)
            for j, r in enumerate(rr):
                a, b = MI[keys[r]]; sel = np.linspace(0, b - a - 1, Lm).astype(int) if b - a > Lm else np.arange(b - a)
                x[j, :len(sel)] = (torch.from_numpy(MV[a + sel].astype(np.float32)) - cm[colors[r]]) / msd; mk[j, :len(sel)] = True
            out[rr] = torch.log_softmax(m(x.to(DEV), mk.to(DEV)).float(), 1).cpu().numpy()
        return out
    return logp


def main():
    logp = build()
    hold = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])
    keys, cols = list(hold['key']), list(hold['color']); ocols = ['W' if c == 'B' else 'B' for c in cols]
    Tt = logp(keys, cols, ['logs/trunk_moves_holdout_mixed', 'logs/trunk_moves_holdout_rest'])
    z = np.load('logs/rank_head_RL_holdout.npz', allow_pickle=True); R = dict(zip(z['ids'], z['logp']))
    agree = float(np.mean([np.argmax(t) == np.argmax(R[k]) for k, t in zip(keys, Tt)]))
    print('推論驗證：目標方 argmax 和 rank_head_RL_holdout 一致 %.4f' % agree, flush=True)
    if agree < 0.98:
        print('一致率不足 → 不用', flush=True); json.dump({'agree': agree, 'pass': False}, open('logs/kg_rlm.json', 'w')); return
    To = logp(keys, ocols, ['logs/trunk_moves_holdout_opp'])
    okm = np.isfinite(To).all(1); print('對手方有向量 %d / %d 盤' % (okm.sum(), len(keys)), flush=True)
    RLm = dict(zip(keys, np.where(okm[:, None], Tt + np.nan_to_num(To), Tt)))
    ts, tc, os_, oc, tr, _ = raw(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    m3 = Fusion(use_cnn=False).fit(kg_features(ts, tc), z_(len(tr)), tr['rank'].map(L.index).values)
    hts, htc, hos, hoc, hg, _ = raw(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                                    ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hy = hg['rank'].map(L.index).values; G3 = m3.game_logp(merged_feat(hts, htc, hos, hoc), z_(len(hy)))
    GM = np.stack([RLm[k] for k in hg['key']]); GT = np.stack([R[k] for k in hg['key']])
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups); ns = np.array([n for _, n, _ in qs]); Y = np.array([hy[i[0]] for _, _, i in qs]); P = np.array([p for p, _, _ in qs])
    agg = lambda G: np.stack([G[i].mean(0) for _, _, i in qs])
    M3, MM, MT = agg(G3), agg(GM), agg(GT); s3 = rank_score(expected_score_decision(M3 * 4), Y)
    up = np.unique(P); pidx = {p: np.where(P == p)[0] for p in up}
    rb = np.random.default_rng(0); B = [np.concatenate([pidx[p] for p in rb.choice(up, len(up))]) for _ in range(1000)]
    print('RLm 單獨 %.4f（RL 目標方單獨 %.4f、kg3 %.4f）' % (rank_score(expected_score_decision(MM * 4), Y).mean(),
          rank_score(expected_score_decision(MT * 4), Y).mean(), s3.mean()), flush=True)
    per = {l: rank_score(expected_score_decision((M3 + l * MM) * 4), Y) for l in LAM}
    cvs = np.zeros(len(Y)); picks = []
    for r in range(5):
        half = set(np.random.default_rng(1300 + r).choice(up, len(up) // 2, replace=False)); a = np.array([p in half for p in P])
        for A in (a, ~a):
            l = max(LAM, key=lambda l: per[l][A].mean()); picks.append(l); cvs[~A] += per[l][~A] / 5
    d = cvs - s3; lo, hi = np.percentile([d[b].mean() for b in B], [2.5, 97.5])
    sig = [L[k] for k in range(10) if np.percentile([d[b][Y[b] == k].mean() for b in B if (Y[b] == k).any()], 97.5) < 0]
    ok = d.mean() >= 0.03 and not sig
    print('kg3 + λ·RLm：%s｜交叉驗證 %.4f（%+.4f，%+.4f～%+.4f）λ %s｜5/10/15/20 盤 %s｜各等級 %s｜顯著退步 %s → %s' % (
        ' '.join('λ%g %.4f' % (l, v.mean()) for l, v in per.items()), cvs.mean(), d.mean(), lo, hi, picks,
        ' '.join('%+.4f' % d[ns == n].mean() for n in (5, 10, 15, 20)), ' '.join('%s %+.3f' % (L[k], d[Y == k].mean()) for k in range(10)),
        '、'.join(sig) or '無', '通過' if ok else '沒通過'), flush=True)
    json.dump({'agree': agree, 'cv': float(cvs.mean()), 'gain': float(d.mean()), 'ci': [float(lo), float(hi)], 'sig_bad': sig, 'picks': picks,
               'pass': bool(ok)}, open('logs/kg_rlm.json', 'w'), ensure_ascii=False, indent=1)
    if ok:
        ids, cs = [], []
        for split in ('public', 'private'):
            t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
            for _, r in t.iterrows():
                for i in range(1, int(r['num_games']) + 1):
                    ids.append('%s#%d' % (r['question_id'], i)); cs.append(r['color_%d' % i])
        At = logp(ids, cs, ['logs/trunk_moves_ranktest']); Ao = logp(ids, ['W' if c == 'B' else 'B' for c in cs], ['logs/trunk_moves_ranktest_opp'])
        np.savez('logs/rank_head_RLm_test.npz', ids=np.array(ids, dtype=object), logp=np.where(np.isfinite(Ao), At + np.nan_to_num(Ao), At))
        lam = max(LAM, key=lambda l: per[l].mean())
        print(subprocess.run([sys.executable, 'kg_rl_submit.py', 'RLm', str(lam)], capture_output=True, text=True).stdout, flush=True)


if __name__ == '__main__':
    main()
