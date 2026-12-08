#!/usr/bin/env python
"""export_attention_fig3c.py - model-attention panels for manuscript Fig. 3c.

Adapted from inference/gradcam_patientA.py, pointed at the CLEAN checkpoint
(v21c_a2_film_cd) and generalized to both modalities. For each (accession, finding)
pair: forward once, take the finding's MIL most-attended slice s*, compute the
last-block CLS->patch attention on s* (register tokens keep it clean), and save
the raw slice + normalized attention map + metadata to an npz; panel assembly
happens locally. These are model-attention localizations, NOT lesion masks.

Run on argus01 (short inference, testing node):
    python export_attention_fig3c.py
"""
import os, sys, glob, json
import numpy as np, torch
from PIL import Image

sys.path.insert(0, "/path/to/code/Phase9_V21/training")
import train_mil_v21 as t
from train_mil_v21 import CrohnV21Dataset, V21UnifiedMIL, _build_transforms
import joblib

ROOT = "/path/to/data/Phase9_V21"
CKPT_DIR = f"{ROOT}/checkpoints/v21c_a2_film_cd"
TEST = f"{ROOT}/data_clean_cd/test.csv"
OUT = f"{ROOT}/presentation_assets/fig3c_attention"
_cases_json = f"{ROOT}/presentation_assets/supp_prep/attention_cases.json"
CASES = [(acc, v["modality"], v["findings"])
         for acc, v in json.load(open(_cases_json)).items()]
GRID = 14

os.makedirs(OUT, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"
_, val_t = _build_transforms()
scaler_path = os.path.join(CKPT_DIR, "clinical_scaler.joblib")
scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
ckpt = torch.load(f"{CKPT_DIR}/best_model.pt", map_location=device, weights_only=False)
model = V21UnifiedMIL(num_labels=t.NUM_LABELS, hidden_dim=t.HIDDEN_DIM, dropout=0.0,
                      modality_dropout=0.0, clinical_dim=t.CLINICAL_DIM,
                      conditioning=ckpt.get("conditioning", "film")).to(device)
model.load_state_dict(ckpt["model_state_dict"]); model.eval()
print(f"loaded {CKPT_DIR} (conditioning={ckpt.get('conditioning')}) on {device}")

meta_all = {}
for mod_filter in ("mr", "ct"):
    ds = CrohnV21Dataset(TEST, transform=val_t, scaler=scaler, is_train=False,
                         modality_filter=mod_filter)
    for acc, mod, findings in CASES:
        if mod != mod_filter:
            continue
        idxs = [i for i, s in enumerate(ds.samples) if s[4] == acc]
        if not idxs:
            print(f"!! {acc} not in {mod} test set, skipped"); continue
        t2, t1, has_t1, labels, is_sick, sacc, mod_id, clin = ds[idxs[0]]
        labels = labels.numpy().astype(int)
        t2g = t2.unsqueeze(0).to(device)
        t1g = t1.unsqueeze(0).to(device)
        attn = {}
        hooks = [head.register_forward_hook(lambda m, i_, o, k=k: attn.__setitem__(k, o.detach()))
                 for k, head in enumerate(model.attention_heads)]
        with torch.no_grad():
            logits = model(t2g, t1g, has_t1.view(1).to(device), mod_id.view(1).to(device),
                           clinical=clin.unsqueeze(0).to(device))
            probs = torch.sigmoid(logits)[0].cpu().numpy()
        for h in hooks:
            h.remove()

        # original slices for display: samples[i][0] is already the ordered list of 16 paths
        orig_files = [s for s in ds.samples if s[4] == acc][0][0]

        for f in findings:
            fi = t.LABEL_NAMES.index(f)
            a_i = attn[fi][0].cpu().numpy()
            s_star = int(a_i.argmax())
            with torch.no_grad():
                sl = t2g[0, s_star:s_star + 1]
                out = model.t2_backbone.model(pixel_values=sl, output_attentions=True)
                A = out.attentions[-1][0]
                patch = A[:, 0, -GRID * GRID:].mean(0).reshape(GRID, GRID).float().cpu().numpy()
            cam = (patch - patch.min()) / (patch.max() - patch.min() + 1e-8)
            orig = np.array(Image.open(orig_files[s_star]).convert("L")) if orig_files else None
            key = f"{acc}_{f}"
            np.savez_compressed(os.path.join(OUT, key + ".npz"),
                                cam=cam, orig=orig if orig is not None else np.zeros((2, 2)),
                                mil_attention=a_i, s_star=s_star)
            meta_all[key] = {"accession": acc, "modality": mod, "finding": f,
                             "prob": float(probs[fi]), "label": int(labels[fi]),
                             "s_star": s_star,
                             "mil_attention_max": float(a_i[s_star])}
            print(f"{acc} [{mod}] {f}: pred {probs[fi]:.3f} label {labels[fi]} "
                  f"slice {s_star} (MIL attn {a_i[s_star]:.3f})")

json.dump(meta_all, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
print("WROTE ->", OUT)
