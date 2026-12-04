"""把官方 KataGo Human SL checkpoint 重存成只含 config 與權重的版本，讓 torch.load(weights_only=True) 可以讀。
python tools/make_clean_ckpt.py [external/models/b18c384nbt-humanv0.ckpt]
→ external/models/b18c384nbt-humanv0.clean.ckpt、external/models/b18c384nbt-humanv0.config.json
只對官方來源（katagotraining.org）下載的檔案使用：原始檔需要 weights_only=False 載入。
"""
import json
import sys

import torch

src = sys.argv[1] if len(sys.argv) > 1 else 'external/models/b18c384nbt-humanv0.ckpt'
dst = src.replace('.ckpt', '.clean.ckpt')
ck = torch.load(src, map_location='cpu', weights_only=False)
keep = {k: ck[k] for k in ('config', 'model', 'swa_model') if k in ck}
torch.save(keep, dst)
json.dump(keep['config'], open(src.replace('.ckpt', '.config.json'), 'w'))
print('寫出 %s（保留 %s）' % (dst, ', '.join(keep)))
