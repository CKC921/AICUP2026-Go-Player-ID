"""B12（由 b10_embed.py 複製）：用 HLALL（7 個 HL 模型串接）嵌入多組棋局（一次讀入、三個模型共用），存 logs/b10_emb_<組>.npz（ids、emb 384 維）。
  TRUNK_LOCAL=1 HL_EMBED_CPU=1 python b10_embed.py trainref holdout_t holdout_o test_t test_o [train8k_o]
"""
import os, sys, json, glob, time
os.environ['TRUNK_LOCAL'] = '1'
import numpy as np, pandas as pd, torch
from trunk_head import AttnHead, load_moves_any, local_color_mean
torch.set_num_threads(6)
DEV = 'cuda' if torch.cuda.is_available() and os.environ.get('HL_EMBED_CPU') != '1' else 'cpu'
TAGS = ['HL5', 'HL5s1', 'HL5s2', 'HL6', 'HL7', 'HL7s1', 'HL7s2']
SETS = [('logs/kg_trunk_trainpl%s.npz' % n, 'rank-packed/kg_trunk_trainpl%s_games.csv' % n) for n in ('', '2', '3', '4', '5')]
flip = lambda c: ['W' if x == 'B' else 'B' for x in c]


def norm_stats():
    feats, rows = {}, []
    for npz, csv in SETS:
        z = np.load(npz, allow_pickle=True); feats.update(zip(z['ids'], z['feat'][:, :384].astype(np.float32))); rows.append(pd.read_csv(csv))
    g = pd.concat(rows, ignore_index=True); g = g[g['key'].isin(feats)].drop_duplicates('key')
    X = np.stack([feats[k] for k in g['key']]); col = g['color'].values
    lm = local_color_mean([s for s, _ in SETS], [c for _, c in SETS])
    mmu = {c: torch.from_numpy(np.concatenate([X[col == c].mean(0), lm[c]])) for c in 'BW'}
    sd = []
    for d in ('logs/trunk_moves_trainpl', 'logs/trunk_moves_trainpl_loc'):
        sh = sorted(glob.glob(d + '/shard_*.npz'))[:20]
        sd.append(np.concatenate([np.load(f, allow_pickle=True)['vecs'][::10] for f in sh]).astype(np.float32).std(0))
    return mmu, torch.from_numpy(np.concatenate(sd) + 1e-6)


def group(name):
    if name == 'trainref':
        rows = []
        for n in ('', '2', '3', '4', '5', '6', '7'):
            d = pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % n); d['set'] = n or '1'; rows.append(d)
        g = pd.concat(rows, ignore_index=True)
        return list(g['key']), list(g['color']), ['logs/trunk_moves_trainpl%s' % n for n in ('', '2', '3', '4', '5', '6', '7')]
    if name in ('holdout_t', 'holdout_o'):
        g = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')], ignore_index=True)
        return (list(g['key']), list(g['color']), ['logs/trunk_moves_holdout_mixed', 'logs/trunk_moves_holdout_rest']) if name == 'holdout_t' else \
               (list(g['key']), flip(g['color']), ['logs/trunk_moves_holdout_opp'])
    if name in ('test_t', 'test_o'):
        ids, cols = [], []
        for split in ('public', 'private'):
            t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
            for _, r in t.iterrows():
                for i in range(1, int(r['num_games']) + 1):
                    ids.append('%s#%d' % (r['question_id'], i)); cols.append(r['color_%d' % i])
        return (ids, cols, ['logs/trunk_moves_ranktest']) if name == 'test_t' else (ids, flip(cols), ['logs/trunk_moves_ranktest_opp'])
    if name.startswith('trainopp'):     # B15：訓練第 n 批棋局的對手方
        n = int(name[8:]); g = pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % ('' if n == 1 else n))
        return list(g['key']), flip(g['color']), ['logs/trunk_moves_trainpl%d_opp' % n]
    if name == 'hm_o':      # C14：混合 holdout 的對手方（原本那一色在 holdout_opp、新棋局在 mixed_new_oppB）
        g = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv')
        return list(g['key']), flip(g['color']), ['logs/trunk_moves_holdout_opp', 'logs/trunk_moves_mixed_new_oppB']
    if name == 't2_o':
        ids, cols = [], []
        for split in ('public', 'private'):
            c = pd.read_csv(f'tests/player_identification_candidates2_{split}.csv', dtype=str, keep_default_na=False)
            ids += list(c['game_id']); cols += list(c['color'])
            q = pd.read_csv(f'tests/player_identification_test2_{split}.csv', dtype=str, keep_default_na=False)
            for _, r in q.iterrows():
                for i in range(1, int(r['num_games']) + 1):
                    ids.append('%s#%d' % (r['question_id'], i)); cols.append(r['color_%d' % i])
        return ids, flip(cols), ['logs/trunk_moves_test2pools_oppB']
    if name == 'train8k_o':
        g = pd.read_csv('rank-packed/kg_train_games.csv')
        return list(g['key']), flip(g['color']), ['logs/trunk_moves_train8kB_opp']
    raise ValueError(name)


def main(names):
    mmu, msd = norm_stats()
    models = []
    for t in TAGS:
        a = json.load(open('runs-trunk/%s_args.json' % t))
        m = AttnHead(din=768, d=a.get('d', 256)).to(DEV); m.load_state_dict(torch.load('runs-trunk/%s_best.pth' % t, map_location=DEV)); m.eval(); models.append(m)
    for name in names:
        keys, cols, dirs = group(name); t0 = time.time()
        E = np.full((len(keys), 128 * len(TAGS)), np.nan, np.float32)
        CH = 12000
        for c0 in range(0, len(keys), CH):
            kk = keys[c0:c0 + CH]; mm = 'logs/b12_tmp_%s.npy' % name
            MV, MI = load_moves_any(dirs, kk, 0, mm)
            ok = [i for i, k in enumerate(kk) if k in MI and MI[k][1] > MI[k][0]]
            with torch.no_grad():
                for s in range(0, len(ok), 256):
                    rr = ok[s:s + 256]
                    Lm = min(256, max(MI[kk[r]][1] - MI[kk[r]][0] for r in rr))
                    x = torch.zeros(len(rr), Lm, 768); msk = torch.zeros(len(rr), Lm, dtype=torch.bool)
                    for j, r in enumerate(rr):
                        p0, p1 = MI[kk[r]]
                        sel = np.linspace(0, p1 - p0 - 1, Lm).astype(int) if p1 - p0 > Lm else np.arange(p1 - p0)
                        x[j, :len(sel)] = (torch.from_numpy(MV[p0 + sel].astype(np.float32)) - mmu[cols[c0 + r]]) / msd
                        msk[j, :len(sel)] = True
                    x, msk = x.to(DEV), msk.to(DEV)
                    outs = [Fn_norm(m(x, msk).float().cpu().numpy()) for m in models]
                    E[[c0 + r for r in rr]] = np.concatenate(outs, 1) / np.sqrt(len(models))
            del MV
            for suf in ('', '_g', '_l'):
                f = mm.replace('.npy', suf + '.npy')
                if os.path.exists(f): os.remove(f)
            print('  %s：%d / %d 盤  %.1f 分' % (name, min(c0 + CH, len(keys)), len(keys), (time.time() - t0) / 60), flush=True)
        miss = int(np.isnan(E[:, 0]).sum())
        np.savez('logs/b12_emb_%s.npz' % name, ids=np.array(keys, dtype=object), emb=E)
        print('完成 %s：%d 盤（缺 %d）%.1f 分' % (name, len(keys), miss, (time.time() - t0) / 60), flush=True)


def Fn_norm(V):
    return V / (np.linalg.norm(V, axis=1, keepdims=True) + 1e-9)


if __name__ == '__main__':
    main(sys.argv[1:])
