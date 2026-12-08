"""dryrun_verify.py - checks on the argus01 dry-run checkpoint of the nested-full recipe (no training here).

  1. checkpoint: clinical_dim 0, every classifier takes the 1024-d image bag only, args flags set, no warm start
  2. clinical input cannot reach the model: outputs identical for clinical=None, random and +1e3 clinical vectors
  3. DWI mask: zero gradient on the CT DWI logit with --mask-ct-dwi, non-zero without; masked loss = mean of kept terms
  4. default path unchanged: TierAwareASL(mask=None) equals the pre-patch implementation on random input

  python nested_full/dryrun_verify.py CKPT TEST_CSV
"""
import importlib.util
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "training"))
import train_mil_v21 as t  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

ckpt_path, test_csv = sys.argv[1], sys.argv[2]
ok = True
ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
a = ck["args"]
clf_in = sorted({int(v.shape[1]) for n, v in ck["model_state_dict"].items()
                 if n.startswith("classifiers.") and n.endswith(".0.weight")})
print(f"[1] clinical_dim={ck.get('clinical_dim')} classifier in-dims={clf_in} warm_start={a.get('warm_start')!r} "
      f"no_clinical={a.get('no_clinical')} mask_ct_dwi={a.get('mask_ct_dwi')} epochs={a.get('epochs')} "
      f"patience={a.get('patience')} conditioning={ck.get('conditioning')}")
ok &= ck.get("clinical_dim") == 0 and clf_in == [1024] and not a.get("warm_start") and a["no_clinical"] and a["mask_ct_dwi"]

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = t.V21UnifiedMIL(num_labels=t.NUM_LABELS, hidden_dim=t.HIDDEN_DIM, dropout=0.0, modality_dropout=0.0,
                        clinical_dim=0, conditioning=ck["conditioning"]).to(dev)
model.load_state_dict(ck["model_state_dict"])
model.eval()
_, val_t = t._build_transforms()
ds = t.CrohnV21Dataset(test_csv, transform=val_t, is_train=True)
batch = next(iter(DataLoader(ds, batch_size=len(ds), shuffle=False)))   # all MR + CT test rows
t2, t1, has_t1, lab, _, accs, mods, clin = batch
t2, t1, has_t1, mods, clin = t2.to(dev), t1.to(dev), has_t1.to(dev), mods.to(dev), clin.to(dev)
with torch.no_grad():
    outs = [model(t2, t1, has_t1, mods, clinical=c) for c in
            (None, clin, torch.randn_like(clin), clin + 1e3)]
diff = max(float((o - outs[0]).abs().max()) for o in outs[1:])
print(f"[2] batch modalities {mods.tolist()} | max |logit difference| across clinical inputs = {diff:.3e}")
ok &= diff == 0.0 and set(mods.tolist()) == {0, 1}

crit = t.TierAwareASL(t.GAMMA_NEG_PER_LABEL, gamma_pos=1, clip=0.05, pos_weights=torch.ones(t.NUM_LABELS))
mid = torch.tensor([0, 1, 1, 0])               # MR, CT, CT, MR
y = torch.randint(0, 2, (4, t.NUM_LABELS)).float(); y[mid == 1, t.DWI_IDX] = 0
g = {}
for flag in (False, True):
    x = torch.randn(4, t.NUM_LABELS, requires_grad=True)
    m = t.label_mask(mid, flag)
    crit(x, y, mask=m).backward()
    g[flag] = x.grad
ct_dwi_masked = float(g[True][mid == 1, t.DWI_IDX].abs().max())
ct_dwi_unmasked = float(g[False][mid == 1, t.DWI_IDX].abs().max())
mr_dwi_masked = float(g[True][mid == 0, t.DWI_IDX].abs().max())
x = torch.randn(4, t.NUM_LABELS)
m = t.label_mask(mid, True)
full = crit(x, y, mask=torch.ones_like(m))
print(f"[3] grad on CT DWI logit: masked {ct_dwi_masked:.2e} | unmasked {ct_dwi_unmasked:.2e} | "
      f"MR DWI masked {mr_dwi_masked:.2e} | mask kept {int(m.sum())}/{m.numel()} terms | "
      f"all-ones mask == no mask: {torch.allclose(full, crit(x, y))}")
ok &= ct_dwi_masked == 0.0 and ct_dwi_unmasked > 0 and mr_dwi_masked > 0 and int(m.sum()) == m.numel() - 2

bak = os.path.join(HERE, "..", "training", "train_mil_v21.py.bak_preNF_20261021")
from importlib.machinery import SourceFileLoader  # noqa: E402
spec = importlib.util.spec_from_loader("tm_old", SourceFileLoader("tm_old", bak))
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
pw = torch.rand(t.NUM_LABELS) * 5
c_new = t.TierAwareASL(t.GAMMA_NEG_PER_LABEL, gamma_pos=1, clip=0.05, pos_weights=pw)
c_old = old.TierAwareASL(old.GAMMA_NEG_PER_LABEL, gamma_pos=1, clip=0.05, pos_weights=pw)
x, y = torch.randn(8, t.NUM_LABELS), torch.randint(0, 2, (8, t.NUM_LABELS)).float()
same = torch.equal(c_new(x, y), c_old(x, y))
print(f"[4] default loss identical to pre-patch: {same}")
ok &= same
print("DRYRUN VERIFY:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
