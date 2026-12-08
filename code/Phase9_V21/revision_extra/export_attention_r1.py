#!/usr/bin/env python
"""export_attention_r1.py - Fig. 3c and Figs. S6/S7 attention panels from the R1 production model.

Same method and cases as inference/export_attention_fig3c.py (submitted model v21c_a2_film_cd),
pointed at the revision production model heldout_full_img/prod/seed_42 (images only, no V20 warm
start, CT DWI masked). For each (accession, finding): forward once, take the finding's MIL
most-attended slice s*, last-block CLS->patch attention on s*, save slice + map + metadata.

Gate: the forward-pass probability of every case must match the stored held-out test prediction
(predictions/heldout_full_img/prod/seed_42_test_{mr,ct}.csv, GPU bf16) within TOL, else exit 1.

Run on argus01 (CPU, short):
    srun -p normal -w argus01 -c 8 --mem=32G -t 60 python export_attention_r1.py
"""
import os, sys, json
import importlib.util as _u
# CPU job: peft imports bitsandbytes, whose triton kernels fail without a GPU driver; the model does not use it
# (same workaround as revision_extra/time_infer.py --hide-bnb)
_f = _u.find_spec
_u.find_spec = lambda n, *x, **k: None if n.split(".")[0] == "bitsandbytes" else _f(n, *x, **k)
import numpy as np, pandas as pd, torch
from PIL import Image

sys.path.insert(0, "/path/to/code/Phase9_V21/training")
import train_mil_v21 as t
from train_mil_v21 import CrohnV21Dataset, V21UnifiedMIL, _build_transforms
import joblib

ROOT = "/path/to/data/Phase9_V21"
CKPT_DIR = f"{ROOT}/checkpoints/heldout_full_img/prod/seed_42"
PRED = f"{ROOT}/predictions/heldout_full_img/prod/seed_42_test_{{}}.csv"
TEST = f"{ROOT}/data_clean_cd/test.csv"
OUT = f"{ROOT}/clean_cd/v3_outcomes/fig_r1/attention_r1"
CASES = [(acc, v["modality"], v["findings"]) for acc, v in
         json.load(open(f"{ROOT}/presentation_assets/supp_prep/attention_cases.json")).items()]
GRID, TOL = 14, 0.02

os.makedirs(OUT, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
_, val_t = _build_transforms()
scaler = joblib.load(os.path.join(CKPT_DIR, "clinical_scaler.joblib"))
ckpt = torch.load(f"{CKPT_DIR}/best_model.pt", map_location=device, weights_only=False)
clinical_dim = int(ckpt.get("clinical_dim", t.CLINICAL_DIM))
model = V21UnifiedMIL(num_labels=t.NUM_LABELS, hidden_dim=t.HIDDEN_DIM, dropout=0.0,
                      modality_dropout=0.0, clinical_dim=clinical_dim,
                      conditioning=ckpt.get("conditioning", "film")).to(device)
model.load_state_dict(ckpt["model_state_dict"]); model.eval()
print(f"loaded {CKPT_DIR} (conditioning={ckpt.get('conditioning')}, clinical_dim={clinical_dim}) on {device}")

meta_all, diffs, missing = {}, [], []
for mod_filter in ("mr", "ct"):
    stored = pd.read_csv(PRED.format(mod_filter)).set_index("accession_number")
    ds = CrohnV21Dataset(TEST, transform=val_t, scaler=scaler, is_train=False,
                         modality_filter=mod_filter)
    for acc, mod, findings in CASES:
        if mod != mod_filter:
            continue
        idxs = [i for i, s in enumerate(ds.samples) if s[4] == acc]
        if not idxs or acc not in stored.index:
            missing.append(acc); print(f"!! {acc} not in {mod} test set / stored preds"); continue
        t2, t1, has_t1, labels, is_sick, sacc, mod_id, clin = ds[idxs[0]]
        labels = labels.numpy().astype(int)
        t2g, t1g = t2.unsqueeze(0).to(device), t1.unsqueeze(0).to(device)
        attn = {}
        hooks = [head.register_forward_hook(lambda m, i_, o, k=k: attn.__setitem__(k, o.detach()))
                 for k, head in enumerate(model.attention_heads)]
        with torch.no_grad():
            logits = model(t2g, t1g, has_t1.view(1).to(device), mod_id.view(1).to(device),
                           clinical=(clin.unsqueeze(0).to(device) if clinical_dim > 0 else None))
            probs = torch.sigmoid(logits)[0].float().cpu().numpy()
        for h in hooks:
            h.remove()
        orig_files = [s for s in ds.samples if s[4] == acc][0][0]

        for f in findings:
            fi = t.LABEL_NAMES.index(f)
            d = abs(float(probs[fi]) - float(stored.loc[acc, f"pred_{f}"]))
            diffs.append(d)
            a_i = attn[fi][0].float().cpu().numpy()
            s_star = int(a_i.argmax())
            with torch.no_grad():
                out = model.t2_backbone.model(pixel_values=t2g[0, s_star:s_star + 1], output_attentions=True)
                A = out.attentions[-1][0]
                patch = A[:, 0, -GRID * GRID:].mean(0).reshape(GRID, GRID).float().cpu().numpy()
            cam = (patch - patch.min()) / (patch.max() - patch.min() + 1e-8)
            orig = np.array(Image.open(orig_files[s_star]).convert("L"))
            key = f"{acc}_{f}"
            np.savez_compressed(os.path.join(OUT, key + ".npz"), cam=cam, orig=orig,
                                mil_attention=a_i, s_star=s_star)
            meta_all[key] = {"accession": acc, "modality": mod, "finding": f,
                             "prob": float(probs[fi]), "prob_stored": float(stored.loc[acc, f"pred_{f}"]),
                             "label": int(labels[fi]), "s_star": s_star,
                             "mil_attention_max": float(a_i[s_star])}
            print(f"{acc} [{mod}] {f}: pred {probs[fi]:.3f} (stored {stored.loc[acc, f'pred_{f}']:.3f}) "
                  f"label {labels[fi]} slice {s_star} (MIL attn {a_i[s_star]:.3f})")

json.dump(meta_all, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
print(f"cases {len(meta_all)} | missing {missing} | max |prob - stored| {max(diffs):.4g}")
if missing or max(diffs) > TOL:
    print("GATE FAILED"); sys.exit(1)
print("GATE OK ->", OUT)
