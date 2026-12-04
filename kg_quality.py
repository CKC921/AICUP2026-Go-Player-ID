"""競賽二：KataGo 一般（最強）網路的落子品質特徵。

外部資源：kata1-b18c384nbt-s9996604416-d4316597426（KataGo Neural Network License），
https://media.katagotraining.org/uploaded/networks/zips/kata1/kata1-b18c384nbt-s9996604416-d4316597426.zip（raw checkpoint）

每盤棋評估每一個局面（下每一手前，以及最後一手之後），對目標玩家的每一手算：
  實際落子在 policy 的 log 機率、名次；勝率損失 = 下前自己勝率 − (1 − 下後對手勝率)；目數損失 = 下前領先 − (−下後對手領先)
每盤特徵（整盤 + 開局/中盤/官子）：平均勝率損失、平均目數損失（截在 −5～30）、勝率損失 > 0.05 與 > 0.2 的比例、
  平均 log 機率、首選比例、平均 log(名次+1)

  python kg_quality.py run       # holdout 6,000 + 第一批訓練玩家 8,000 盤 → logs/kg_quality.npz（可續跑）
  python kg_quality.py eval      # 分盤數、分等級比較 kg3 vs kg3 + 品質特徵
  python kg_quality.py test      # 競賽二測試題 → logs/kg_quality_test.npz
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

import kg_rank as K
from go_fix import parse_game

sys.path.insert(0, 'external/KataGo/python')
from katago.game.board import Board  # noqa: E402
from katago.game.gamestate import GameState  # noqa: E402

CKPT = 'external/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426/model.ckpt'
PHASES = (50, 150)
NF = 7


def all_inputs(args):
    """一盤棋的所有局面（第 0 手前 … 最後一手後）→ (bins, globs, 實際落點 policy 位置[每手], 下的人是否為目標[每手], 手數)。"""
    sgf, color = args
    feat = K._features()
    hd, stones, moves = parse_game(sgf)
    rules = dict(GameState.RULES_JAPANESE)
    rules['whiteKomi'] = 6.5 if hd == 0 else 0.5
    gs = GameState(19, rules)
    for r, c in stones:
        gs.board.set_stone(Board.BLACK, gs.board.loc(c, r))
    if stones:
        gs.board.set_pla(Board.WHITE)
        gs.boards = [gs.board.copy()]
    target = Board.BLACK if color == 'B' else Board.WHITE
    bins, globs, pos, is_t = [], [], [], []
    for c, mv in moves:
        pla = Board.BLACK if c == 'b' else Board.WHITE
        if gs.board.pla != pla:
            gs.board.set_pla(pla)
        b, g = gs.get_input_features(feat)
        bins.append(b[0].astype(np.uint8)); globs.append(g[0])
        pos.append(361 if mv is None else mv[0] * 19 + mv[1])
        is_t.append(pla == target)
        try:
            gs.play(pla, Board.PASS_LOC if mv is None else gs.board.loc(mv[1], mv[0]))
        except Exception:
            pos.pop(); is_t.pop(); bins.pop(); globs.pop()
            break
    if not pos:
        return None
    b, g = gs.get_input_features(feat)          # 最後一手之後的局面（輪到對方）
    bins.append(b[0].astype(np.uint8)); globs.append(g[0])
    return np.stack(bins), np.stack(globs), np.array(pos), np.array(is_t)


@torch.no_grad()
def evaluate(model, bins, globs, batch=256):
    """每個局面 → (policy log_softmax (N,362), 輪到的一方勝率 (N,), 輪到的一方領先目數 (N,))。"""
    lps, wins, leads = [], [], []
    for s in range(0, len(bins), batch):
        b = torch.from_numpy(bins[s:s + batch]).cuda().float()
        g = torch.from_numpy(globs[s:s + batch]).cuda()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            o = model(b, g)
        out = model.postprocess_output(o)[0]
        lps.append(torch.log_softmax(out[0][:, 0, :].float(), 1).cpu())
        wins.append(torch.softmax(out[1].float(), 1)[:, 0].cpu())
        leads.append(out[10].float().cpu())
    return torch.cat(lps).numpy(), torch.cat(wins).numpy(), torch.cat(leads).numpy()


def game_features(lp, win, lead, pos, is_t):
    n = len(pos)
    idx = np.arange(n)
    a_lp = lp[idx, pos]
    rank = (lp[:n] > a_lp[:, None]).sum(1)
    wloss = win[:n] - (1 - win[1:n + 1])
    sloss = np.clip(lead[:n] - (-lead[1:n + 1]), -5, 30)
    top = rank == 0
    ph = np.digitize(idx, PHASES)
    F = []
    for sel in [is_t] + [is_t & (ph == k) for k in range(3)]:
        if sel.sum() == 0:
            F += [0] * NF
            continue
        F += [wloss[sel].mean(), sloss[sel].mean(), (wloss[sel] > 0.05).mean(), (wloss[sel] > 0.2).mean(),
              a_lp[sel].mean(), top[sel].mean(), np.log1p(rank[sel]).mean()]
    return np.array(F, np.float32)


def load_model():
    from katago.train.load_model import load_model as lm
    m, _, _ = lm(CKPT, use_swa=False, device='cuda', pos_len=19, verbose=False)
    m.eval()
    return m


def run(ids, sgfs, colors, out_path, save_every=500, chunk=100):
    done = {}
    if os.path.exists(out_path):
        d = np.load(out_path, allow_pickle=True)
        done = dict(zip(d['ids'], d['feat']))
        print('續跑：已完成 %d 盤' % len(done), flush=True)
    todo = [k for k, i in enumerate(ids) if i not in done]
    model = load_model()

    def save():
        ks = [i for i in ids if i in done]
        np.savez(out_path + '.tmp.npz', ids=np.array(ks, dtype=object), feat=np.stack([done[i] for i in ks]))
        os.replace(out_path + '.tmp.npz', out_path)

    t0 = time.time()
    parts = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
    with Pool(10, maxtasksperchild=500) as pool:
        nxt = pool.map_async(all_inputs, [(sgfs[k], colors[k]) for k in parts[0]], chunksize=4) if parts else None
        n = 0
        for j, part in enumerate(parts):
            res = nxt.get()
            nxt = pool.map_async(all_inputs, [(sgfs[k], colors[k]) for k in parts[j + 1]], chunksize=4) if j + 1 < len(parts) else None
            for k, x in zip(part, res):
                n += 1
                if x is None:
                    done[ids[k]] = np.zeros(4 * NF, np.float32)
                    continue
                lp, win, lead = evaluate(model, x[0], x[1])
                done[ids[k]] = game_features(lp, win, lead, x[2], x[3])
                if n % save_every == 0:
                    save()
                    el = time.time() - t0
                    print('  %d/%d 盤  %.1f 分  預估剩 %.1f 分' % (n, len(todo), el / 60, el / n * (len(todo) - n) / 60), flush=True)
    save()
    print('完成 %s（%d 盤）%.1f 分' % (out_path, len(done), (time.time() - t0) / 60), flush=True)


def main_run():
    g = pd.concat([pd.read_csv('rank-packed/kg_holdout_games.csv'), pd.read_csv('rank-packed/kg_holdout_ext_games.csv'),
                   pd.read_csv('rank-packed/kg_train_games.csv')], ignore_index=True)
    sgf = K.load_training_sgf(g['key'])
    run(list(g['key']), [sgf[k] for k in g['key']], list(g['color']), 'logs/kg_quality.npz')


def main_test():
    ids, sgfs, colors = [], [], []
    for split in ('public', 'private'):
        t = pd.read_csv(f'tests/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        for _, r in t.iterrows():
            for i in range(1, int(r['num_games']) + 1):
                ids.append('%s#%d' % (r['question_id'], i)); sgfs.append(r['sgf_%d' % i]); colors.append(r['color_%d' % i])
    run(ids, sgfs, colors, 'logs/kg_quality_test.npz')


def main_eval():
    from kg_check_n import load
    from kg_fusion import Fusion
    from kg_fusion_n import questions
    from rank_v2 import expected_score_decision, rank_score
    q = np.load('logs/kg_quality.npz', allow_pickle=True)
    Q = dict(zip(q['ids'], q['feat']))
    Xt, Xm, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    keep = np.array([k in Q for k in g['key']])
    Xt, y, g = Xt[keep], y[keep], g[keep].reset_index(drop=True)
    Qtr = np.stack([Q[k] for k in g['key']])
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hk = np.array([k in Q for k in hg['key']])
    hXm, hy, hg = hXm[hk], hy[hk], hg[hk].reset_index(drop=True)
    Qh = np.stack([Q[k] for k in hg['key']])
    print('訓練 %d 盤、holdout %d 盤（都有品質特徵）' % (len(y), len(hy)))
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); qp = np.array([p for p, _, _ in qs])
    Y = np.array([hy[i[0]] for _, _, i in qs])
    z = np.zeros((len(y), 0)); hz = np.zeros((len(hy), 0))
    res = {}
    for name, tr, te in (('kg3（Human SL）', Xt, hXm),
                         ('kg3 + 品質特徵', np.concatenate([Xt, Qtr], 1), np.concatenate([hXm, Qh], 1)),
                         ('只用品質特徵', Qtr, Qh)):
        fm = Fusion(use_cnn=False).fit(tr, z, y)
        glp = fm.game_logp(te, hz)
        M = np.stack([glp[i].mean(0) for _, _, i in qs])
        pred = expected_score_decision(M * 4)
        res[name] = rank_score(pred, Y)
        per = [res[name][ns == n].mean() for n in (5, 10, 15, 20)]
        hi = Y >= 6
        print('%-16s 5/10/15/20 盤 %s | 平均 %.4f | 3D–6D 題 %.4f、D–2D 題 %.4f | 單盤準確率 %.3f' % (
            name, ' '.join('%.4f' % x for x in per), np.mean(per), res[name][hi].mean(), res[name][~hi].mean(),
            (glp.argmax(1) == hy).mean()), flush=True)
    a, b = res['kg3 + 品質特徵'], res['kg3（Human SL）']
    rng = np.random.default_rng(0)
    up = np.unique(qp)
    for n in (5, 10, 15, 20, 'all', '3D-6D'):
        m = (ns == n) if isinstance(n, int) else (Y >= 6 if n == '3D-6D' else np.ones(len(ns), bool))
        idx = [np.where(m & (qp == p))[0] for p in up]
        idx = [v for v in idx if len(v)]
        boots = [(a - b)[np.concatenate([idx[k] for k in rng.choice(len(idx), len(idx))])].mean() for _ in range(500)]
        print('  加入品質特徵的差距 %-6s：%+.4f（%+.4f ～ %+.4f）' % (n, (a - b)[m].mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)))


# 品質特徵每段 7 個：0 勝率損失、1 目數損失、2 損失>0.05、3 損失>0.2、4 log 機率、5 首選比例、6 log(名次+1)
VARIANTS = {'目數損失版': [1, 4, 5, 6], '勝率+目數損失版': [0, 1, 2, 3, 4, 5, 6]}


def qcols(cols):
    return [seg * NF + c for seg in range(4) for c in cols]


def main_decide():
    """夜間自動判斷：分盤數 + 對手偏弱子集；符合條件寫 logs/quality_decision.json（pass=True、variant）。"""
    import json
    from kg_check_n import load
    from kg_fusion import Fusion, kg_features
    from kg_fusion_n import questions
    from rank_v2 import expected_score_decision, rank_score
    q = np.load(os.environ.get('QUALITY_NPZ', 'logs/kg_quality.npz'), allow_pickle=True)
    Q = dict(zip(q['ids'], q['feat']))
    Xt, Xm, y, g = load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv'])
    keep = np.array([k in Q for k in g['key']]); Xt, y, g = Xt[keep], y[keep], g[keep].reset_index(drop=True)
    Qtr = np.stack([Q[k] for k in g['key']])
    hXt, hXm, hy, hg = load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'],
                            ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                            ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])
    hk = np.array([k in Q for k in hg['key']])
    hXt, hXm, hy, hg = hXt[hk], hXm[hk], hy[hk], hg[hk].reset_index(drop=True)
    Qh = np.stack([Q[k] for k in hg['key']])
    z, hz = np.zeros((len(y), 0)), np.zeros((len(hy), 0))
    # 對手 − 目標的 KataGo 估計等級（只用目標訓練的校正模型，分別套在目標、對手特徵上）
    mt = Fusion(use_cnn=False).fit(Xt, z, y)
    O = {}
    for p in ('logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'):
        d = np.load(p, allow_pickle=True)
        O.update({k: (s_, c_) for k, s_, c_ in zip(d['ids'], d['sums'], d['cnts'])})
    oX = kg_features(np.stack([O[k][0] for k in hg['key']]), np.stack([O[k][1] for k in hg['key']]))
    er = lambda X: (np.exp(mt.game_logp(X, hz)) * np.arange(10)).sum(1)
    gap = er(oX) - er(hXt)
    groups = {}
    for i, (p, c) in enumerate(zip(hg['player_id'], hg['color'])):
        groups.setdefault((p, c), []).append(i)
    qs = questions(groups)
    ns = np.array([n for _, n, _ in qs]); qp = np.array([p for p, _, _ in qs])
    Y = np.array([hy[i[0]] for _, _, i in qs])
    qgap = np.array([gap[i].mean() for _, _, i in qs])
    weak = qgap < 0
    print('holdout %d 盤、%d 題；對手偏弱（題目平均 對手−目標 < 0）的題 %d（整體平均差 %+.3f）' % (len(hy), len(qs), weak.sum(), gap.mean()), flush=True)

    def score(tr, te):
        fm = Fusion(use_cnn=False).fit(tr, z, y)
        glp = fm.game_logp(te, hz)
        M = np.stack([glp[i].mean(0) for _, _, i in qs])
        return rank_score(expected_score_decision(M * 4), Y)
    base = score(Xt, hXm)
    rng = np.random.default_rng(0)
    up = np.unique(qp)

    def ci(diff, m):
        idx = [np.where(m & (qp == p))[0] for p in up]
        idx = [v for v in idx if len(v)]
        b = [diff[np.concatenate([idx[k] for k in rng.choice(len(idx), len(idx))])].mean() for _ in range(500)]
        return np.percentile(b, 2.5), np.percentile(b, 97.5)
    out = {'base': {'per_n': [float(base[ns == n].mean()) for n in (5, 10, 15, 20)], 'all': float(base.mean()),
                    'weak': float(base[weak].mean())}}
    print('kg3（基準）           5/10/15/20 盤 %s | 整體 %.4f | 對手偏弱子集 %.4f' % (
        ' '.join('%.4f' % x for x in out['base']['per_n']), base.mean(), base[weak].mean()), flush=True)
    best = None
    for name, cols in VARIANTS.items():
        cc = qcols(cols)
        sc = score(np.concatenate([Xt, Qtr[:, cc]], 1), np.concatenate([hXm, Qh[:, cc]], 1))
        d = sc - base
        per = [float(d[ns == n].mean()) for n in (5, 10, 15, 20)]
        ok = d.mean() >= 0.01 and min(per) >= 0 and d[weak].mean() >= 0
        lo, hi = ci(d, np.ones(len(d), bool))
        out[name] = {'diff_per_n': per, 'diff_all': float(d.mean()), 'diff_all_ci': [float(lo), float(hi)],
                     'diff_weak': float(d[weak].mean()), 'diff_weak_ci': [float(x) for x in ci(d, weak)],
                     'diff_3D6D': float(d[Y >= 6].mean()), 'pass': bool(ok)}
        print('%-14s 差距 5/10/15/20 盤 %s | 整體 %+.4f（%+.4f～%+.4f）| 對手偏弱 %+.4f | 3D–6D %+.4f → %s' % (
            name, ' '.join('%+.4f' % x for x in per), d.mean(), lo, hi, d[weak].mean(), d[Y >= 6].mean(),
            '符合' if ok else '不符合'), flush=True)
        if ok and (best is None or d.mean() > out[best]['diff_all']):
            best = name
    out['pass'] = best is not None
    out['variant'] = best
    json.dump(out, open(os.environ.get('QUALITY_DECISION', 'logs/quality_decision.json'), 'w'), ensure_ascii=False, indent=1)
    print('判斷：%s' % ('採用 ' + best if best else '不採用'), flush=True)
    if not best:
        raise SystemExit(3)      # 不採用：讓接力流程知道（跳過補算測試題）


def main_kg6():
    """kg3 做法 + 品質特徵（logs/quality_decision.json 的版本）→ submission_rank_kg6.csv。"""
    import json
    from kg_check_n import load
    from kg_fusion import Fusion
    from kg_predict4 import merged_feat
    from rank_v2 import expected_score_decision
    dec = json.load(open('logs/quality_decision.json'))
    cc = qcols(VARIANTS[dec['variant']])
    q = np.load('logs/kg_quality.npz', allow_pickle=True); Q = dict(zip(q['ids'], q['feat']))
    parts = [load(['logs/kg_train8k.npz'], ['logs/kg_train8k_opp.npz'], ['rank-packed/kg_train_games.csv']),
             load(['logs/kg_holdout.npz', 'logs/kg_holdout_ext.npz'], ['logs/kg_holdout_opp.npz', 'logs/kg_holdout_opp2.npz'],
                  ['rank-packed/kg_holdout_games.csv', 'rank-packed/kg_holdout_ext_games.csv'])]
    Xs, ys = [], []
    for Xt, Xm, y, g in parts:
        k = np.array([kk in Q for kk in g['key']])
        Xs.append(np.concatenate([Xt[k], np.stack([Q[kk] for kk in g['key'][k]])[:, cc]], 1)); ys.append(y[k])
    X, y = np.concatenate(Xs), np.concatenate(ys)
    print('kg6：%s；校正模型訓練 %d 盤' % (dec['variant'], len(y)), flush=True)
    fm = Fusion(use_cnn=False).fit(X, np.zeros((len(y), 0)), y)
    t = np.load('logs/kg_rank_test.npz', allow_pickle=True)
    o = np.load('logs/kg_rank_test_opp.npz', allow_pickle=True)
    qt = np.load('logs/kg_quality_test.npz', allow_pickle=True); QT = dict(zip(qt['ids'], qt['feat']))
    oi = {k: i for i, k in enumerate(o['ids'])}; ii = [oi[k] for k in t['ids']]
    TX = np.concatenate([merged_feat(t['sums'], t['cnts'], o['sums'][ii], o['cnts'][ii]),
                         np.stack([QT[k] for k in t['ids']])[:, cc]], 1)
    tg = fm.game_logp(TX, np.zeros((len(t['ids']), 0)))
    LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
    qid = np.array([i.split('#')[0] for i in t['ids']])
    rows = []
    for split in ('public', 'private'):
        for qq in pd.read_csv(f'tests/rank_prediction_test_{split}.csv', usecols=['question_id'])['question_id']:
            rows.append([qq, LEVELS[expected_score_decision(tg[qid == qq].mean(0, keepdims=True) * 4)[0]]])
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank'])
    sub.to_csv('submission_rank_kg6.csv', index=False)
    k3 = pd.read_csv('submission_rank_kg3.csv')
    d = sub['pred_rank'].map(LEVELS.index) - k3['pred_rank'].map(LEVELS.index)
    print('寫出 submission_rank_kg6.csv；預測分布 %s；和 kg3 不同 %d / 800（往高 %d、往低 %d）' % (
        sub['pred_rank'].value_counts().reindex(LEVELS).fillna(0).astype(int).to_dict(), (d != 0).sum(), (d > 0).sum(), (d < 0).sum()))


if __name__ == '__main__':
    {'run': main_run, 'eval': main_eval, 'test': main_test, 'decide': main_decide, 'kg6': main_kg6}[sys.argv[1]]()
