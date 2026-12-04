"""ArcFace embedding 的自動評估 + （有效時）產生 P7。給夜間接力用，全部用 CPU。

  python emb_eval.py A1
1. test2 型模擬題（只用驗證玩家，A1 沒看過他們）上比較：
   P6 的 test2 設定（h20i:1,p5i:2,mi:4,r5:0.2 + 池內 CSLS）vs 加入 embedding（e:0.5…8）
2. 結果寫到 logs/arcface_eval_<tag>.json；最佳增益寫到 logs/arcface_gain_<tag>.txt（第一行 = 增益數字）
3. 增益 ≥ 0.005 → 替 test2 兩個池的棋局算 embedding（CPU），產生 submission_player_P7.csv 並檢查格式
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

import player_fp2 as F

BASE = 'h20i:1,p5i:2,mi:4,r5:0.2'
NORM = 'cslsc_k10_a0.5'
WEIGHTS = tuple(float(x) for x in os.environ.get('EMB_WEIGHTS', '1,2,4,8,12,16,20').split(','))


def evaluate(tag, seeds=(0, 1, 2)):
    t0 = time.time()
    d = F.load()
    meta = pd.read_csv('rank-packed/meta.csv')
    valp = set(open('rank-packed/val_players.txt').read().split())
    val_rows = np.where(meta['player_id'].isin(valp).values)[0]
    key2lp = dict(zip(meta['key'].values[val_rows], np.load('runs/E4_hd/val_logp.npy')))
    ez = np.load(f'runs-emb/{tag}/val_emb.npz', allow_pickle=True)
    k2e = dict(zip(ez['key'], ez['emb'].astype(np.float32)))
    dv = d[d['player_id'].isin(valp)]
    for g, k in zip(dv['moves'], dv['key']):
        F.RANKLP[g] = key2lp[k]
        F.EMB[g] = k2e[k]
    sims = [F.simulate(dv, 'v2', s) for s in seeds]
    gids = [x for cand, qs in sims for gl in cand.values() for x in gl['B'] + gl['W']]
    gids += [x for cand, qs in sims for _, _, q in qs for x in q['B'] + q['W']]
    F.ensure_patterns(gids, d['color'].tolist())
    specs = [BASE, 'e:1'] + ['%s,e:%g' % (BASE, w) for w in WEIGHTS]
    res = {}
    for spec in specs:
        cfg = F.parse_cfg(spec)
        evs = []
        for cand, qs in sims:
            fams, players, S, truth = F.score_matrix(cfg, cand, qs)
            ns = np.array([n for _, n, _ in qs])
            evs.append(F.eval_matrix(F.normalize(S, NORM, fams, cand, players), truth, ns))
        res[spec] = {'v2': float(np.mean([e['all'] for e in evs])),
                     **{'n%d' % n: float(np.mean([e[n] for e in evs])) for n in (1, 2, 3, 5)}}
        print('%-36s test2 型 %.4f | 1/2/3/5 盤 %s' % (spec, res[spec]['v2'],
              ' '.join('%.3f' % res[spec]['n%d' % n] for n in (1, 2, 3, 5))), flush=True)
    base = res[BASE]['v2']
    best = max((s for s in specs if s.startswith(BASE + ',e:')), key=lambda s: res[s]['v2'])
    gain = res[best]['v2'] - base
    json.dump({'results': res, 'base': base, 'best': best, 'gain': gain}, open(f'logs/arcface_eval_{tag}.json', 'w'), indent=1)
    with open(f'logs/arcface_gain_{tag}.txt', 'w') as f:
        f.write('%.4f\n%s\n' % (gain, best))
    print('基準 %.4f；最佳 %s = %.4f（增益 %+.4f）；%.1f 分' % (base, best, res[best]['v2'], gain, (time.time() - t0) / 60), flush=True)
    return gain, best


def embed_test2(tag):
    """test2 兩個池所有棋局的 embedding（CPU）→ runs-emb/<tag>/test2_emb.npz（id 和 player_fp2 的 gid_names 一致）。
    整盤視窗版（args 有 window）會用前 max_pos 手、每 stride 手一個視窗平均。"""
    from functools import partial
    from multiprocessing import Pool
    import go_seq
    from emb_train import GameEncoder, embed
    from rank_games_cpu import collect_test2
    a = json.load(open(f'runs-emb/{tag}/args.json'))
    W, T = a.get('window', 0), a.get('max_pos', 128)
    torch.set_num_threads(6)
    model = GameEncoder(d=a['d'], layers=a['layers'], T=T)
    model.load_state_dict(torch.load(f'runs-emb/{tag}/model.pth', map_location='cpu'))
    model.eval()
    ids, sgfs, colors = collect_test2()
    with Pool(6) as pool:
        res = pool.map(partial(go_seq.game_seq, T=T if W else 128), sgfs, chunksize=64)
    data = {'loc': torch.from_numpy(np.stack([r[0] for r in res])),
            'pat': torch.from_numpy(np.stack([r[1] for r in res])),
            'mover': torch.from_numpy(np.stack([r[2] for r in res])),
            'hd': torch.from_numpy(np.array([r[3] for r in res], np.int8)),
            'color_b': torch.from_numpy(np.array([c == 'B' for c in colors]))}
    data['len'] = (data['loc'] != 362).sum(1).long()
    emb = embed(model, data, np.arange(len(ids)), 'cpu', batch=256, W=W, stride=a.get('stride', 64), start=a.get('start', -1))
    np.savez(f'runs-emb/{tag}/test2_emb.npz', ids=np.array(ids, dtype=object), emb=emb.astype(np.float16))
    print('test2 兩個池 embedding：%d 盤' % len(ids), flush=True)


def main(tag):
    gain, best = evaluate(tag)
    if gain < 0.005:
        print('增益不足 0.005，不產生 P7')
        return
    embed_test2(tag)
    w = best.split('e:')[1]
    out = 'submission_player_P7.csv' if tag == 'A1' else 'submission_player_P7_%s.csv' % tag
    F.main_predict('h20i:1,p5i:2,mi:12', out, '%s,e:%s' % (BASE, w),
                   'runs/E4_hd/test2_game_logp.npz', NORM, f'runs-emb/{tag}/test2_emb.npz')
    r = subprocess.run([sys.executable, 'validate_submission.py', 'player', out], capture_output=True, text=True)
    print(r.stdout)
    open('logs/%s_validate.txt' % out[:-4], 'w').write(r.stdout)


if __name__ == '__main__':
    main(sys.argv[1])
