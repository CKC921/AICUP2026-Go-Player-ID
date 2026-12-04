"""B10（對手辨識 → 對手已知等級）/ B11（目標方風格最近鄰）：產生每盤證據 logs/rank_head_B10|B11_{holdout,test}.npz，再交給 kg_rl_eval.py。
規則見 EXPERIMENTS.md「競賽二 B10 / B11」（看結果前寫定）。
"""
import json, re, sys
import numpy as np, pandas as pd
import kg_rank as K

L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
TAUS = (0.03,)
unit = lambda V: V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


def load_emb(name):
    z = np.load('logs/b10_emb_%s.npz' % name, allow_pickle=True)
    return list(z['ids']), z['emb']


def main():
    rows = []
    for n in ('', '2', '3', '4', '5', '6'):
        d = pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % n); d['set'] = int(n or 1); rows.append(d)
    meta = pd.concat(rows, ignore_index=True).drop_duplicates('key').set_index('key')
    ids, E = load_emb('trainref'); E = unit(E); ok = np.isfinite(E[:, 0])
    m = meta.loc[ids]; ref = ok & (m['set'].values <= 5); cal = ok & (m['set'].values == 6)
    players = np.array(sorted(m['player_id'][ref].unique())); pidx = {p: i for i, p in enumerate(players)}
    prank = m[ref].groupby('player_id')['rank'].first().reindex(players).map(L.index).values
    pi = np.array([pidx.get(p, -1) for p in m['player_id']]); col = m['color'].values
    D = E.shape[1]
    proto = {'mix': np.zeros((len(players), D))}
    for c in 'BW': proto[c] = np.zeros((len(players), D))
    np.add.at(proto['mix'], pi[ref], E[ref])
    for c in 'BW':
        s = ref & (col == c); np.add.at(proto[c], pi[s], E[s])
    has = {c: np.linalg.norm(proto[c], axis=1) > 0 for c in 'BW'}
    for c in 'BW': proto[c][~has[c]] = proto['mix'][~has[c]]
    proto = {k: unit(v) for k, v in proto.items()}
    print('參考：%d 位訓練玩家、%d 盤（第 1–5 批）；校正：第 6 批 %d 盤' % (len(players), ref.sum(), cal.sum()), flush=True)

    def sims(V, cols, kind):
        if kind == 'mix': return V @ proto['mix'].T
        S = np.empty((len(V), len(players)), np.float32)
        for c in 'BW':
            w = np.array(cols) == c
            if w.any(): S[w] = V[w] @ proto[c].T
        return S

    # 在第 6 批挑原型種類和 τ（只用身分）
    ci = np.where(cal & (pi >= 0))[0]
    best = None; res = {}
    for kind in ('mix',):
        ll = {t: 0.0 for t in TAUS}; acc = 0
        for s0 in range(0, len(ci), 4000):
            b = ci[s0:s0 + 4000]; S = sims(E[b], col[b], kind); tr = pi[b]
            acc += int((S.argmax(1) == tr).sum())
            for t in TAUS:
                Z = S / t; Z -= Z.max(1, keepdims=True); lp = Z - np.log(np.exp(Z).sum(1, keepdims=True))
                ll[t] += float(lp[np.arange(len(b)), tr].sum())
        res[kind] = {'top1': acc / len(ci), 'll': {str(t): v / len(ci) for t, v in ll.items()}}
        print('原型 %s：第 6 批單盤認對率 %.4f；平均 log 機率 %s' % (kind, acc / len(ci), ' '.join('τ%g %.3f' % (t, v / len(ci)) for t, v in ll.items())), flush=True)
        for t in TAUS:
            if best is None or ll[t] / len(ci) > best[2]: best = (kind, t, ll[t] / len(ci))
    kind, tau, _ = best
    print('→ 用原型 %s、τ = %g' % (kind, tau), flush=True)

    def rank_post(V, cols):
        V = unit(np.nan_to_num(V)); Q = np.zeros((len(V), 10))
        for s0 in range(0, len(V), 4000):
            S = sims(V[s0:s0 + 4000], cols[s0:s0 + 4000], kind) / tau; S -= S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
            for o in range(10): Q[s0:s0 + 4000, o] = P[:, prank == o].sum(1)
        return Q

    # 第 6 批目標方 q 的平均（B11 用）+ 等級對了的比例（診斷）
    Q6 = rank_post(E[ci], col[ci]); qbar = Q6.mean(0)
    t6 = prank[pi[ci]]
    print('診斷：第 6 批（目標方，本人在參考裡）q 的 argmax = 真實等級 %.3f；q̄ = %s' % ((Q6.argmax(1) == t6).mean(), np.round(qbar, 3).tolist()), flush=True)

    def hd_of(sgfs):
        return np.array([int(re.search(r'HD\[(\d+)\]', s).group(1)) if re.search(r'HD\[(\d+)\]', s) else 0 for s in sgfs])
    bucket0 = lambda hd, tc: np.where(hd == 0, 0, np.where(hd == 1, np.where(tc == 'B', 1, 2), np.where(tc == 'B', 3, 4)))
    _oc = np.load('logs/kg_outcome.npz', allow_pickle=True); WIN = dict(zip(_oc['ids'], _oc['win_t'] > 0.5))
    bucket = lambda hd, tc, keys: bucket0(hd, tc) + 5 * np.array([int(WIN[k]) for k in keys])

    # 等級關係矩陣（第一批 8,000 盤：對手方 q × 目標已知等級）
    import os
    HAVE8 = os.path.exists('logs/b10_emb_train8k_o.npz') and 'B11only' not in sys.argv
    if HAVE8:
      g8 = pd.read_csv('rank-packed/kg_train_games.csv'); i8, E8 = load_emb('train8k_o'); assert list(g8['key']) == i8
      oc8 = np.array(['W' if c == 'B' else 'B' for c in g8['color']]); Q8 = rank_post(E8, oc8)
      s8 = K.load_training_sgf(g8['key']); b8 = bucket(hd_of([s8[k] for k in g8['key']]), g8['color'].values, list(g8['key'])); y8 = g8['rank'].map(L.index).values
      C = np.ones((10, 10, 10))
      for b, t, q in zip(b8, y8, Q8): C[b, t] += q
      Pt_o = C / C.sum(1, keepdims=True); Pb = C.sum(2) / C.sum((1, 2))[:, None]
      eo8 = (Q8 * np.arange(10)).sum(1)
      print('診斷：第一批 對手期望等級 vs 目標等級 相關 %.3f；各組盤數 %s' % (np.corrcoef(eo8, y8)[0, 1], np.bincount(b8, minlength=10).tolist()), flush=True)

    def ev_b10(Q, b):
        return np.log(np.einsum('no,nto->nt', Q, Pt_o[b]) + 1e-12) - np.log(Pb[b])

    hg = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')], ignore_index=True)
    sh = K.load_training_sgf(hg['key']); bh = bucket(hd_of([sh[k] for k in hg['key']]), hg['color'].values, list(hg['key']))
    tid, tcol, tsgf = [], [], []
    for split in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                tid.append('%s#%d' % (r['question_id'], i)); tcol.append(r['color_%d' % i]); tsgf.append(r['sgf_%d' % i])
    tcol = np.array(tcol); bt = bucket(hd_of(tsgf), tcol, tid)
    flip = lambda c: np.where(np.asarray(c) == 'B', 'W', 'B')
    out = {'calib': res, 'kind': kind, 'tau': tau}
    for name, side in (('B14', 'o'),):
        ih, Eh = load_emb('holdout_' + side); it_, Et = load_emb('test_' + side)
        assert ih == list(hg['key']) and it_ == tid
        hc = hg['color'].values if side == 't' else flip(hg['color'].values); tc = tcol if side == 't' else flip(tcol)
        Qh, Qt = rank_post(Eh, hc), rank_post(Et, tc)
        if name == 'B14':
            eh, et = ev_b10(Qh, bh), ev_b10(Qt, bt)
        else:
            eh, et = np.log(Qh + 1e-3) - np.log(qbar + 1e-3), np.log(Qt + 1e-3) - np.log(qbar + 1e-3)
        np.savez('logs/rank_head_%s_holdout.npz' % name, ids=np.array(list(hg['key']), dtype=object), logp=eh)
        np.savez('logs/rank_head_%s_test.npz' % name, ids=np.array(tid, dtype=object), logp=et)
        eqh, eqt = (Qh * np.arange(10)).sum(1), (Qt * np.arange(10)).sum(1)
        yh = hg['rank'].map(L.index).values
        out[name] = {'holdout_E_rank_mean': float(eqh.mean()), 'test_E_rank_mean': float(eqt.mean()), 'holdout_corr_with_target': float(np.corrcoef(eqh, yh)[0, 1])}
        print('%s：q 期望等級和 holdout 目標等級相關 %.3f；q 期望等級平均 holdout %.2f、測試 %.2f' % (name, out[name]['holdout_corr_with_target'], eqh.mean(), eqt.mean()), flush=True)
    json.dump(out, open('logs/b14_eval.json', 'w'), indent=1, ensure_ascii=False)


if __name__ == '__main__':
    main()
