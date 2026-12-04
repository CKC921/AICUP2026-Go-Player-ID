"""同一次前向同時存「全域平均」和「落子點」兩種每手主幹向量（= kg_trunk.py 跑兩次：一般 + TRUNK_LOCAL=1）。

  python kg_trunk_both.py trainpl6         # 第 6 批訓練玩家（抽樣同 kg_trunk.main_trainplN）→ 兩份輸出 + done 標記
  python kg_trunk_both.py verify5 [n]      # 第 5 批前 n 盤重抽，和已存的兩份每手向量逐盤比對（一致性檢查）
"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
os.environ.pop('TRUNK_LOCAL', None)
import kg_trunk as KT
import kg_rank as K


@torch.no_grad()
def trunk_both(model, meta, bins, globs, pos, batch=256):
    from katago.train.model_pytorch import ExtraOutputs
    og, ol = [], []
    for s in range(0, len(bins), batch):
        b = torch.from_numpy(bins[s:s + batch]).cuda().float()
        g = torch.from_numpy(globs[s:s + batch]).cuda()
        eo = ExtraOutputs(['trunkfinal'])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            model(b, g, input_meta=meta.expand(len(b), -1) if meta is not None else None, extra_outputs=eo)
        t = eo.returned['trunkfinal'].float()
        og.append(t.mean((2, 3)).cpu())
        p = torch.from_numpy(np.minimum(pos[s:s + batch], 360)).cuda().long()
        v = t.flatten(2)[torch.arange(len(p), device=t.device), :, p]
        v[torch.from_numpy(pos[s:s + batch] >= 361).cuda()] = 0
        ol.append(v.cpu())
    return torch.cat(og).numpy(), torch.cat(ol).numpy()


def run_both(ids, sgfs, colors, out_path, moves_dir, save_every=500, chunk=200):
    outs = {'g': (out_path, moves_dir), 'l': (out_path.replace('.npz', '_loc.npz'), moves_dir + '_loc')}
    done = {t: {} for t in outs}; mv = {t: ([], []) for t in outs}
    for t, (op, md) in outs.items():
        os.makedirs(md, exist_ok=True)
        if os.path.exists(op):
            d = np.load(op, allow_pickle=True); done[t] = dict(zip(d['ids'], d['feat']))
    todo = [k for k, i in enumerate(ids) if i not in done['g'] or i not in done['l']]
    print('續跑：全域已完成 %d、落子點已完成 %d；待做 %d 盤' % (len(done['g']), len(done['l']), len(todo)), flush=True)
    model, metas = K.load_kg(profiles=[KT.PROFILE]); meta = metas[:1]

    def save():
        for t, (op, md) in outs.items():
            mi, mvv = mv[t]
            if mi:
                j = len([f for f in os.listdir(md) if f.startswith('shard_')])
                off = np.cumsum([0] + [len(v) for v in mvv])
                np.savez(os.path.join(md, 'shard_%04d.npz' % j), ids=np.array(mi, dtype=object), offsets=off, vecs=np.concatenate(mvv).astype(np.float16))
                mi.clear(); mvv.clear()
            ks = [i for i in ids if i in done[t]]
            np.savez(op + '.tmp.npz', ids=np.array(ks, dtype=object), feat=np.stack([done[t][i] for i in ks]))
            os.replace(op + '.tmp.npz', op)
    t0 = time.time(); C = 384
    parts = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
    with Pool(int(os.environ.get('TRUNK_PROCS', 6)), maxtasksperchild=500) as pool:
        nxt = pool.map_async(K.game_inputs, [(sgfs[k], colors[k]) for k in parts[0]], chunksize=4) if parts else None
        n = 0
        for j, part in enumerate(parts):
            res = nxt.get()
            nxt = pool.map_async(K.game_inputs, [(sgfs[k], colors[k]) for k in parts[j + 1]], chunksize=4) if j + 1 < len(parts) else None
            for k, x in zip(part, res):
                n += 1
                if x is None:
                    for t in outs: done[t][ids[k]] = np.zeros(2 * C, np.float16)
                    continue
                vg, vl = trunk_both(model, meta, x[0], x[1], pos=x[2])
                for t, v in (('g', vg), ('l', vl)):
                    done[t][ids[k]] = np.concatenate([v.mean(0), v.std(0)]).astype(np.float16)
                    mv[t][0].append(ids[k]); mv[t][1].append(v.astype(np.float16))
                if n % save_every == 0:
                    save(); el = time.time() - t0
                    print('  %d/%d 盤  %.1f 分  預估剩 %.1f 分' % (n, len(todo), el / 60, el / n * (len(todo) - n) / 60), flush=True)
    save()
    print('完成 %s + _loc（%d 盤）%.1f 分' % (out_path, len(done['g']), (time.time() - t0) / 60), flush=True)


def sample_N(n):
    """同 kg_trunk.main_trainplN 的抽樣（排除 holdout、避開前面所有批次、每人 6 盤、seed n）。"""
    csv = 'rank-packed/kg_trunk_trainpl%d_games.csv' % n
    if not os.path.exists(csv):
        meta = pd.read_csv('rank-packed/meta.csv')
        hp = set(pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv')])['player_id'])
        prev = set(pd.read_csv(KT.TRAINPL_CSV)['key']) | set(pd.read_csv(KT.TRAINPL2_CSV)['key'])
        for k in range(3, n):
            prev |= set(pd.read_csv('rank-packed/kg_trunk_trainpl%d_games.csv' % k)['key'])
        m = meta[~meta['player_id'].isin(hp) & ~meta['key'].isin(prev)]
        rng = np.random.default_rng(n)
        pick = [g.iloc[rng.permutation(len(g))[:6]] for _, g in m.groupby('player_id')]
        sel = pd.concat(pick)[['key', 'player_id', 'rank', 'color']].reset_index(drop=True)
        sel.to_csv(csv, index=False)
        print('第 %d 批抽樣：%d 位玩家、%d 盤' % (n, sel['player_id'].nunique(), len(sel)), flush=True)
    return pd.read_csv(csv)


def main_N(n):
    sel = sample_N(n)
    sgf = K.load_training_sgf(sel['key'])
    run_both(list(sel['key']), [sgf[k] for k in sel['key']], list(sel['color']), 'logs/kg_trunk_trainpl%d.npz' % n, 'logs/trunk_moves_trainpl%d' % n)
    open('logs/done_trunk_trainpl%d' % n, 'w').write('ok\n')


def verify5(nn=300):
    import trunk_head as TH
    sel = pd.read_csv('rank-packed/kg_trunk_trainpl5_games.csv').iloc[:nn]
    sgf = K.load_training_sgf(sel['key'])
    tmp = 'logs/verify_both'
    for f in (tmp + '.npz', tmp + '_loc.npz'):
        if os.path.exists(f): os.remove(f)
    import shutil; shutil.rmtree(tmp + '_mv', ignore_errors=True); shutil.rmtree(tmp + '_mv_loc', ignore_errors=True)
    run_both(list(sel['key']), [sgf[k] for k in sel['key']], list(sel['color']), tmp + '.npz', tmp + '_mv')
    keys = list(sel['key'])
    worst = {}
    for suf in ('', '_loc'):
        A, IA = TH.load_moves(['logs/trunk_moves_trainpl5' + suf], keys)
        B, IB = TH.load_moves([tmp + '_mv' + suf], keys)
        md = 0.0; nbad = 0
        for k in keys:
            if k not in IA or k not in IB: continue
            a = A[IA[k][0]:IA[k][1]].astype(np.float32); b = B[IB[k][0]:IB[k][1]].astype(np.float32)
            if a.shape != b.shape: nbad += 1; continue
            md = max(md, float(np.abs(a - b).max()))
        worst[suf or '_g'] = (md, nbad)
    print('一致性：%s' % worst, flush=True)
    ok = all(v[0] < 1e-2 and v[1] == 0 for v in worst.values())
    print('verify5 →', '通過' if ok else '不通過', flush=True)
    sys.exit(0 if ok else 3)


def main_train8k_opp():
    """第一批 8,000 盤（kg_train_games）對手那一方：全域 + 落子點 → logs/kg_trunk_train8kB_opp(.npz/_loc.npz)、logs/trunk_moves_train8kB_opp(_loc)。"""
    g = pd.read_csv('rank-packed/kg_train_games.csv')
    sgf = K.load_training_sgf(g['key'])
    run_both(list(g['key']), [sgf[k] for k in g['key']], ['W' if c == 'B' else 'B' for c in g['color']],
             'logs/kg_trunk_train8kB_opp.npz', 'logs/trunk_moves_train8kB_opp')
    open('logs/done_trunk_train8kB_opp', 'w').write('ok\n')


def main_c14_opp():
    """C14：混合 holdout 新棋局（另一色）+ test2 兩池的對手方，全域 + 落子點 → logs/kg_trunk_{mixed_new,test2pools}_oppB(.npz/_loc.npz)。"""
    g = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv'); g = g[g['new'] == 1]
    sgf = K.load_training_sgf(g['key'])
    run_both(list(g['key']), [sgf[k] for k in g['key']], ['W' if c == 'B' else 'B' for c in g['color']], 'logs/kg_trunk_mixed_new_oppB.npz', 'logs/trunk_moves_mixed_new_oppB')
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        c = pd.read_csv(f'tests/player_identification_candidates2_{split}.csv', dtype=str, keep_default_na=False)
        ids += list(c['game_id']); sgfs += list(c['sgf_content']); colors += ['W' if x == 'B' else 'B' for x in c['color']]
        q = pd.read_csv(f'tests/player_identification_test2_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in q.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append('W' if r['color_%d' % i] == 'B' else 'B')
    run_both(ids, sgfs, colors, 'logs/kg_trunk_test2pools_oppB.npz', 'logs/trunk_moves_test2pools_oppB')
    open('logs/done_c14_opp', 'w').write('ok\n')


def main_trainopp(n):
    """B15：訓練第 n 批棋局的對手方（全域 + 落子點）→ logs/kg_trunk_trainpl<n>_opp(.npz/_loc.npz)、logs/trunk_moves_trainpl<n>_opp(_loc)。"""
    tag = '' if n == 1 else str(n)
    g = pd.read_csv('rank-packed/kg_trunk_trainpl%s_games.csv' % tag)
    sgf = K.load_training_sgf(g['key'])
    run_both(list(g['key']), [sgf[k] for k in g['key']], ['W' if c == 'B' else 'B' for c in g['color']],
             'logs/kg_trunk_trainpl%s_opp.npz' % n, 'logs/trunk_moves_trainpl%s_opp' % n)
    open('logs/done_trainopp%d' % n, 'w').write('ok\n')


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'trainopp': main_trainopp(int(sys.argv[2]))
    elif a == 'c14_opp': main_c14_opp()
    elif a == 'train8k_opp': main_train8k_opp()
    elif a == 'verify5': verify5(int(sys.argv[2]) if len(sys.argv) > 2 else 300)
    elif a.startswith('trainpl'): main_N(int(a[7:]))
