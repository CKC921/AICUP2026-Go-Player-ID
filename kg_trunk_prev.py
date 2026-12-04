"""競賽一 C11：「對手上一手位置」的主幹向量（同一個前向的 trunkfinal，在上一手（對手）落點取 384 維；第一手 / 上一手 pass 存 0）。
輸出 logs/kg_trunk_<組>_prv.npz（每盤平均 + 標準差）與 logs/trunk_moves_<組>_prv/（每手向量，和全域 / 落子點逐手對齊）。
  python kg_trunk_prev.py trainpl trainpl2 trainpl3 trainpl4 trainpl5 holdout_mixed test2pools
  python kg_trunk_prev.py verify     # 第 5 批前 300 盤：同一程式另存的全域向量和已存的逐盤比對 + 手數對齊檢查
"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
os.environ.pop('TRUNK_LOCAL', None)
import kg_trunk as KT
import kg_rank as K
from go_fix import parse_game


def inputs_with_prev(args):
    x = K.game_inputs(args)
    if x is None:
        return None
    _, _, moves = parse_game(args[0])
    prev = np.array([361 if i == 0 or moves[i - 1][1] is None else moves[i - 1][1][0] * 19 + moves[i - 1][1][1] for i in x[3]])
    return x[0], x[1], x[2], prev


@torch.no_grad()
def trunk_gp(model, meta, bins, globs, prev, batch=256):
    from katago.train.model_pytorch import ExtraOutputs
    og, op = [], []
    for s in range(0, len(bins), batch):
        b = torch.from_numpy(bins[s:s + batch]).cuda().float(); g = torch.from_numpy(globs[s:s + batch]).cuda()
        eo = ExtraOutputs(['trunkfinal'])
        with torch.autocast('cuda', dtype=torch.bfloat16):
            model(b, g, input_meta=meta.expand(len(b), -1) if meta is not None else None, extra_outputs=eo)
        t = eo.returned['trunkfinal'].float()
        og.append(t.mean((2, 3)).cpu())
        p = torch.from_numpy(np.minimum(prev[s:s + batch], 360)).cuda().long()
        v = t.flatten(2)[torch.arange(len(p), device=t.device), :, p]
        v[torch.from_numpy(prev[s:s + batch] >= 361).cuda()] = 0
        op.append(v.cpu())
    return torch.cat(og).numpy(), torch.cat(op).numpy()


def run_prev(ids, sgfs, colors, out_path, moves_dir, save_every=500, chunk=200, keep_g=None):
    """keep_g：verify 用，另存全域向量到這個資料夾。"""
    op, md = out_path.replace('.npz', '_prv.npz'), moves_dir + '_prv'
    os.makedirs(md, exist_ok=True)
    done = {}
    if os.path.exists(op):
        d = np.load(op, allow_pickle=True); done = dict(zip(d['ids'], d['feat']))
    todo = [k for k, i in enumerate(ids) if i not in done]
    print('%s：已完成 %d，待做 %d 盤' % (op, len(done), len(todo)), flush=True)
    model, metas = K.load_kg(profiles=[KT.PROFILE]); meta = metas[:1]
    mi, mv, gi, gv = [], [], [], []

    def save():
        for ii, vv, dd in ((mi, mv, md), (gi, gv, keep_g)):
            if dd and ii:
                os.makedirs(dd, exist_ok=True)
                j = len([f for f in os.listdir(dd) if f.startswith('shard_')])
                off = np.cumsum([0] + [len(v) for v in vv])
                np.savez(os.path.join(dd, 'shard_%04d.npz' % j), ids=np.array(ii, dtype=object), offsets=off, vecs=np.concatenate(vv).astype(np.float16))
            ii.clear(); vv.clear()
        ks = [i for i in ids if i in done]
        np.savez(op + '.tmp.npz', ids=np.array(ks, dtype=object), feat=np.stack([done[i] for i in ks])); os.replace(op + '.tmp.npz', op)
    t0 = time.time(); parts = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
    with Pool(int(os.environ.get('TRUNK_PROCS', 6)), maxtasksperchild=500) as pool:
        nxt = pool.map_async(inputs_with_prev, [(sgfs[k], colors[k]) for k in parts[0]], chunksize=4) if parts else None
        n = 0
        for j, part in enumerate(parts):
            res = nxt.get()
            nxt = pool.map_async(inputs_with_prev, [(sgfs[k], colors[k]) for k in parts[j + 1]], chunksize=4) if j + 1 < len(parts) else None
            for k, x in zip(part, res):
                n += 1
                if x is None:
                    done[ids[k]] = np.zeros(768, np.float16); continue
                vg, vp = trunk_gp(model, meta, x[0], x[1], x[3])
                done[ids[k]] = np.concatenate([vp.mean(0), vp.std(0)]).astype(np.float16)
                mi.append(ids[k]); mv.append(vp.astype(np.float16))
                if keep_g: gi.append(ids[k]); gv.append(vg.astype(np.float16))
                if n % save_every == 0:
                    save(); el = time.time() - t0
                    print('  %d/%d 盤  %.1f 分  預估剩 %.1f 分' % (n, len(todo), el / 60, el / n * (len(todo) - n) / 60), flush=True)
    save()
    print('完成 %s（%d 盤）%.1f 分' % (op, len(done), (time.time() - t0) / 60), flush=True)


def group(name):
    if name.startswith('trainpl'):
        g = pd.read_csv('rank-packed/kg_trunk_%s_games.csv' % name); sgf = K.load_training_sgf(g['key'])
        return list(g['key']), [sgf[k] for k in g['key']], list(g['color']), 'logs/kg_trunk_%s.npz' % name, 'logs/trunk_moves_%s' % name
    if name == 'holdout_mixed':
        g = pd.read_csv('rank-packed/kg_holdout_mixed_games.csv'); sgf = K.load_training_sgf(g['key'])
        return list(g['key']), [sgf[k] for k in g['key']], list(g['color']), 'logs/kg_trunk_holdout_mixed.npz', 'logs/trunk_moves_holdout_mixed'
    if name == 'test2pools':
        ids, sgfs, colors = [], [], []
        for split in ('public', 'private'):
            c = pd.read_csv(f'tests/player_identification_candidates2_{split}.csv', dtype=str, keep_default_na=False)
            ids += list(c['game_id']); sgfs += list(c['sgf_content']); colors += list(c['color'])
            q = pd.read_csv(f'tests/player_identification_test2_{split}.csv', dtype=str, keep_default_na=False)
            for _, r in q.iterrows():
                for i in range(1, int(r['num_games']) + 1):
                    ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
        return ids, sgfs, colors, 'logs/kg_trunk_test2pools.npz', 'logs/trunk_moves_test2pools'
    raise ValueError(name)


def verify(nn=300):
    import shutil, trunk_head as TH
    g = pd.read_csv('rank-packed/kg_trunk_trainpl5_games.csv').iloc[:nn]; sgf = K.load_training_sgf(g['key']); keys = list(g['key'])
    for f in ('logs/verify_prev_prv.npz',): os.path.exists(f) and os.remove(f)
    shutil.rmtree('logs/verify_prev_mv_prv', ignore_errors=True); shutil.rmtree('logs/verify_prev_g', ignore_errors=True)
    run_prev(keys, [sgf[k] for k in keys], list(g['color']), 'logs/verify_prev.npz', 'logs/verify_prev_mv', keep_g='logs/verify_prev_g')
    A, IA = TH.load_moves(['logs/trunk_moves_trainpl5'], keys); B, IB = TH.load_moves(['logs/verify_prev_g'], keys); P, IP = TH.load_moves(['logs/verify_prev_mv_prv'], keys)
    md, bad = 0.0, 0
    for k in keys:
        if k not in IA: continue
        a = A[IA[k][0]:IA[k][1]].astype(np.float32); b = B[IB[k][0]:IB[k][1]].astype(np.float32)
        if a.shape != b.shape or IP[k][1] - IP[k][0] != len(a): bad += 1; continue
        md = max(md, float(np.abs(a - b).max()))
    zero = float(np.mean([np.abs(P[IP[k][0]]).sum() == 0 for k in keys if k in IP]))
    print('verify：全域最大差 %.4g、手數不符 %d、第一手 prev 為 0 的比例 %.2f' % (md, bad, zero), flush=True)
    ok = md < 1e-2 and bad == 0
    print('verify →', '通過' if ok else '不通過', flush=True); sys.exit(0 if ok else 3)


if __name__ == '__main__':
    if sys.argv[1] == 'verify': verify()
    for name in sys.argv[1:]:
        if name != 'verify': run_prev(*group(name))
