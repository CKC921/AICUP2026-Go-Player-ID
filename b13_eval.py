"""B13：封閉集合認人（HLID6）→ 第 7 批認人評估、挑嵌入和 τ（只用身分）→ B10 流程產生 rank_head_B13_*（規則見 EXPERIMENTS.md B13）。"""
import json, re, subprocess, sys
import numpy as np, pandas as pd
import kg_rank as K
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
TAUS = (0.01, 0.015, 0.02, 0.03, 0.05)
unit = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


def hl5ens(V):      # b12 嵌入的前三個模型（HL5、HL5s1、HL5s2）→ HL5ENS 串接
    return np.concatenate([unit(V[:, 128 * i:128 * (i + 1)]) for i in range(3)], 1) / np.sqrt(3)


def emb(kind, name):
    if kind == 'HLID6':
        z = np.load('logs/b13_emb_%s.npz' % name, allow_pickle=True); return list(z['ids']), unit(np.nan_to_num(z['emb']))
    z = np.load('logs/b12_emb_%s.npz' % name, allow_pickle=True); H = hl5ens(np.nan_to_num(z['emb']))
    if kind == 'HL5ENS': return list(z['ids']), H
    i2, A = emb('HLID6', name); assert i2 == list(z['ids'])
    return i2, np.concatenate([A, H], 1) / np.sqrt(2)


def main():
    rows = []
    for n in ('', '2', '3', '4', '5', '6', '7'):
        d = pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % n); d['set'] = int(n or 1); rows.append(d)
    meta = pd.concat(rows, ignore_index=True).drop_duplicates('key').set_index('key')
    out = {}; best = None
    for kind in ('HL5ENS', 'HLID6', 'HLID6+HL5ENS'):
        ids, E = emb(kind, 'trainref'); m = meta.loc[ids]; st = m['set'].values
        ok = np.isfinite(E[:, 0]) & (np.abs(E).sum(1) > 0)
        players = np.array(sorted(m['player_id'].unique())); pidx = {p: i for i, p in enumerate(players)}; pi = np.array([pidx[p] for p in m['player_id']])
        ref = ok & (st <= 6); cal = np.where(ok & (st == 7))[0]
        Pm = np.zeros((len(players), E.shape[1])); np.add.at(Pm, pi[ref], E[ref]); Pm = unit(Pm)
        ll = {t: 0.0 for t in TAUS}; acc = 0
        for s0 in range(0, len(cal), 4000):
            b = cal[s0:s0 + 4000]; S = E[b] @ Pm.T; tr = pi[b]; acc += int((S.argmax(1) == tr).sum())
            for t in TAUS:
                Z = S / t; Z -= Z.max(1, keepdims=True); lp = Z - np.log(np.exp(Z).sum(1, keepdims=True)); ll[t] += float(lp[np.arange(len(b)), tr].sum())
        tbest = max(TAUS, key=lambda t: ll[t]); out[kind] = {'top1': acc / len(cal), 'll': {str(t): v / len(cal) for t, v in ll.items()}, 'tau': tbest}
        print('%s：第 7 批單盤認對率 %.4f（%d 盤）；log 機率 %s → τ %g' % (kind, acc / len(cal), len(cal), ' '.join('τ%g %.3f' % (t, v / len(cal)) for t, v in ll.items()), tbest), flush=True)
        if kind != 'HL5ENS' and (best is None or ll[tbest] / len(cal) > best[2]): best = (kind, tbest, ll[tbest] / len(cal))
    kind, tau, _ = best; out['pick'] = {'kind': kind, 'tau': tau}
    print('→ B13 用 %s、τ %g' % (kind, tau), flush=True)
    # 參考第 1–7 批
    ids, E = emb(kind, 'trainref'); m = meta.loc[ids]; ok = np.isfinite(E[:, 0]) & (np.abs(E).sum(1) > 0)
    players = np.array(sorted(m['player_id'].unique())); pidx = {p: i for i, p in enumerate(players)}; pi = np.array([pidx[p] for p in m['player_id']])
    Pm = np.zeros((len(players), E.shape[1])); np.add.at(Pm, pi[ok], E[ok]); Pm = unit(Pm)
    prank = m.groupby('player_id')['rank'].first().reindex(players).map(L.index).values

    def rank_post(V):
        V = unit(np.nan_to_num(V)); Q = np.zeros((len(V), 10)); C = np.zeros(len(V))
        for s0 in range(0, len(V), 4000):
            S = V[s0:s0 + 4000] @ Pm.T / tau; S -= S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
            C[s0:s0 + 4000] = P.max(1)
            for o in range(10): Q[s0:s0 + 4000, o] = P[:, prank == o].sum(1)
        return Q, C
    hd_of = lambda sgfs: np.array([int(re.search(r'HD\[(\d+)\]', s).group(1)) if re.search(r'HD\[(\d+)\]', s) else 0 for s in sgfs])
    bucket = lambda hd, tc: np.where(hd == 0, 0, np.where(hd == 1, np.where(tc == 'B', 1, 2), np.where(tc == 'B', 3, 4)))
    g8 = pd.read_csv('rank-packed/kg_train_games.csv'); i8, E8 = emb(kind, 'train8k_o'); assert i8 == list(g8['key'])
    Q8, C8 = rank_post(E8); s8 = K.load_training_sgf(g8['key']); b8 = bucket(hd_of([s8[k] for k in g8['key']]), g8['color'].values); y8 = g8['rank'].map(L.index).values
    Cm = np.ones((5, 10, 10))
    for b, t, q in zip(b8, y8, Q8): Cm[b, t] += q
    Pt_o = Cm / Cm.sum(1, keepdims=True); Pb = Cm.sum(2) / Cm.sum((1, 2))[:, None]
    print('第一批：對手期望等級 vs 目標等級相關 %.3f；最像機率 > 0.8 的比例 %.3f（B10 約 0.09）' % (np.corrcoef((Q8 * np.arange(10)).sum(1), y8)[0, 1], (C8 > 0.8).mean()), flush=True)
    hg = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')], ignore_index=True)
    sh = K.load_training_sgf(hg['key']); bh = bucket(hd_of([sh[k] for k in hg['key']]), hg['color'].values)
    tid, tcol, tsgf = [], [], []
    for split in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                tid.append('%s#%d' % (r['question_id'], i)); tcol.append(r['color_%d' % i]); tsgf.append(r['sgf_%d' % i])
    bt = bucket(hd_of(tsgf), np.array(tcol))
    ih, Eh = emb(kind, 'holdout_o'); it_, Et = emb(kind, 'test_o'); assert ih == list(hg['key']) and it_ == tid
    (Qh, Ch), (Qt, Ct) = rank_post(Eh), rank_post(Et)
    ev = lambda Q, b: np.log(np.einsum('no,nto->nt', Q, Pt_o[b]) + 1e-12) - np.log(Pb[b])
    np.savez('logs/rank_head_B13_holdout.npz', ids=np.array(ih, dtype=object), logp=ev(Qh, bh))
    np.savez('logs/rank_head_B13_test.npz', ids=np.array(tid, dtype=object), logp=ev(Qt, bt))
    yh = hg['rank'].map(L.index).values
    out['diag'] = {'holdout_corr': float(np.corrcoef((Qh * np.arange(10)).sum(1), yh)[0, 1]), 'conf08_holdout': float((Ch > 0.8).mean()), 'conf08_test': float((Ct > 0.8).mean())}
    print('holdout 對手期望等級和目標相關 %.3f；最像機率 > 0.8：holdout %.3f、測試 %.3f' % (out['diag']['holdout_corr'], (Ch > 0.8).mean(), (Ct > 0.8).mean()), flush=True)
    json.dump(out, open('logs/b13_eval.json', 'w'), indent=1, ensure_ascii=False)
    r = subprocess.run([sys.executable, '-u', 'kg_rl_eval.py', 'B13'], capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-2000:], flush=True)


if __name__ == '__main__':
    main()
