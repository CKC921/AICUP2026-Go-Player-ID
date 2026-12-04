#!/usr/bin/env python3
"""
AI CUP 2026 圍棋競賽：上傳前的提交檔檢查

每天只能傳 5 次，而且以「最後一次」計分；格式錯的檔案會讓那次上傳作廢。
所以每次上傳前先跑這支，確認 PASS 再傳。

用法：
    python validate_submission.py rank   submission_rank.csv
    python validate_submission.py player submission_player.csv
    （測試集不在 ./tests 的話加 --tests 路徑）

檢查項目：
  rank  ：欄位 question_id,pred_rank；public+private 共 800 題一題不漏、不重複；
          pred_rank 必須是 D C B A 1D 2D 3D 4D 5D 6D 其中之一；印出預測分布
  player：欄位 question_id,top_1..top_5；原測試集＋11/11 新增測試集共 1,600 題；
          每題 5 個人選不可重複、不可空白；前綴必須跟題號相同
          （pub_→pub_p_、priv_→priv_p_、pub2_→pub2_p_、priv2_→priv2_p_），填錯池整份無效；
          填了候選池裡不存在的編號，該格不得分
"""
import argparse
import os
import sys
from collections import Counter

import pandas as pd

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
# (檔名後綴, split, 題號前綴)；競賽一在 11/11 新增了 test2 / candidates2
POOLS = {
    'rank':   [('', 'public', 'pub_'), ('', 'private', 'priv_')],
    'player': [('', 'public', 'pub_'), ('', 'private', 'priv_'),
               ('2', 'public', 'pub2_'), ('2', 'private', 'priv2_')],
}
TASK_FILE = {'rank': 'rank_prediction', 'player': 'player_identification'}


def prefix_of(qid):
    """題號前綴：pub2_ 要先比，避免被當成 pub_ 開頭以外的東西。"""
    for p in ('pub2_', 'priv2_', 'pub_', 'priv_'):
        if qid.startswith(p):
            return p
    return None


def fail(errors, msg):
    errors.append(msg)
    print(f'  FAIL  {msg}')


def load_question_ids(tests, task):
    ids = {}
    for suffix, split, prefix in POOLS[task]:
        p = os.path.join(tests, f'{TASK_FILE[task]}_test{suffix}_{split}.csv')
        if not os.path.exists(p):
            sys.exit(f'找不到 {p}（用 --tests 指定測試集資料夾）')
        ids[prefix] = set(pd.read_csv(p, dtype=str, usecols=['question_id'])['question_id'])
    return ids


def check_raw_file(path, errors):
    with open(path, 'rb') as f:
        head = f.read(4)
    if head.startswith(b'\xef\xbb\xbf'):
        print('  WARN  檔案開頭有 UTF-8 BOM（Excel 另存常見），建議用 pandas to_csv 重存')


def check_ids(sub, ids, errors):
    expected = set().union(*ids.values())
    got = sub['question_id']
    dup = got[got.duplicated()].unique()
    if len(dup):
        fail(errors, f'question_id 重複 {len(dup)} 個，例如 {list(dup[:3])}')
    missing = expected - set(got)
    extra = set(got) - expected
    if missing:
        fail(errors, f'少了 {len(missing)} 題，例如 {sorted(missing)[:3]}'
                     '（每一份測試題都要預測，缺一題整份無效）')
    if extra:
        fail(errors, f'多了 {len(extra)} 個測試集沒有的 question_id，例如 {sorted(extra)[:3]}')
    parts = ' / '.join(f'{p} {(got.map(prefix_of) == p).sum()}' for p in ids)
    should = ' / '.join(f'{len(v)}' for v in ids.values())
    print(f'  題數：{len(sub)}，應為 {len(expected)}（{parts}；應為 {should}）')


def validate_rank(path, tests):
    errors = []
    check_raw_file(path, errors)
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(sub.columns) != ['question_id', 'pred_rank']:
        fail(errors, f'欄位是 {list(sub.columns)}，必須剛好是 question_id,pred_rank'
                     '（常見原因：to_csv 沒加 index=False）')
        return errors
    check_ids(sub, load_question_ids(tests, 'rank'), errors)

    bad = sub[~sub['pred_rank'].isin(LEVELS)]
    if len(bad):
        fail(errors, f'{len(bad)} 題的 pred_rank 不合法，例如 {bad["pred_rank"].unique()[:5].tolist()}'
                     f'；只能是 {" ".join(LEVELS)}（大小寫要一致）')

    cnt = Counter(sub['pred_rank'])
    print('  預測分布：' + '  '.join(f'{lv}:{cnt.get(lv, 0)}' for lv in LEVELS))
    top_lv, top_n = cnt.most_common(1)[0] if cnt else (None, 0)
    if top_n > 0.4 * len(sub):
        print(f'  WARN  有 {top_n / len(sub):.0%} 的題目都預測成 {top_lv}；'
              '如果測試題各級大致平均，這通常代表模型或多盤合併的方式出了問題')
    return errors


def validate_player(path, tests):
    errors = []
    check_raw_file(path, errors)
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = ['question_id'] + [f'top_{k}' for k in range(1, 6)]
    if list(sub.columns) != cols:
        fail(errors, f'欄位是 {list(sub.columns)}，必須剛好是 {",".join(cols)}')
        return errors
    check_ids(sub, load_question_ids(tests, 'player'), errors)

    pools = {}
    for suffix, split, prefix in POOLS['player']:
        p = os.path.join(tests, f'player_identification_candidates{suffix}_{split}.csv')
        pools[prefix] = set(pd.read_csv(p, dtype=str, usecols=['player_id'])['player_id'])

    n_blank = n_dup = n_wrong_pool = 0
    n_unknown_cells = 0
    examples = []
    top1 = Counter()
    for _, r in sub.iterrows():
        qid = r['question_id']
        prefix = prefix_of(qid)
        if prefix is None:
            continue   # check_ids 已經回報
        picks = [r[f'top_{k}'].strip() for k in range(1, 6)]
        top1[picks[0]] += 1
        if any(p == '' for p in picks):
            n_blank += 1
            examples.append(f'{qid}: 有空白')
            continue
        if len(set(picks)) != 5:
            n_dup += 1
            examples.append(f'{qid}: 5 個人選有重複')
        wrong = [p for p in picks if prefix_of(p) != prefix or not p.startswith(prefix + 'p_')]
        if wrong:
            n_wrong_pool += 1
            examples.append(f'{qid}: {wrong[0]} 不是 {prefix}p_ 開頭')
            continue
        unknown = [p for p in picks if p not in pools[prefix]]
        if unknown:
            n_unknown_cells += len(unknown)
            examples.append(f'{qid}: {unknown[0]} 不在候選池檔案裡')
    for n, msg in ((n_blank, '題有空白人選'), (n_dup, '題的 5 個人選有重複'),
                   (n_wrong_pool, '題填了前綴不同的候選人（例如 pub2_ 題填 pub_p_）——整份會被判無效')):
        if n:
            fail(errors, f'{n} {msg}')
    if n_unknown_cells:
        print(f'  WARN  有 {n_unknown_cells} 格填了候選池裡不存在的編號（不會讓整份無效，但那格不得分）')
    for e in examples[:5]:
        print(f'        例：{e}')

    if top1:
        most, most_n = top1.most_common(1)[0]
        print(f'  top_1 共用了 {len(top1)} 位不同玩家；最常出現的 {most} 出現 {most_n} 次')
        if most_n > 20:
            print('  WARN  同一位候選人被排第 1 的次數很多，可能是 embedding 塌縮或沒有正規化'
                  '（不過官方說同一玩家可能對應多題，少量重複是正常的）')
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('task', choices=['rank', 'player'])
    ap.add_argument('file')
    ap.add_argument('--tests', default='./tests')
    args = ap.parse_args()
    print(f'檢查 {args.file}（{args.task}）')
    errors = (validate_rank if args.task == 'rank' else validate_player)(args.file, args.tests)
    if errors:
        print(f'\n結果：FAIL（{len(errors)} 項）——先修好再上傳')
        sys.exit(1)
    print('\n結果：PASS——格式正確，可以上傳')


if __name__ == '__main__':
    main()
