"""time_infer.py - A38 (R1.8): Stage-1 inference time per study of the production model (seed 42, new recipe).

Runs inference/run_inference_v21.py unchanged on the first 1 and the first 21 studies of the production test split,
per modality, 2 repeats each; per-study time = (T21 - T1) / 20 (removes model loading and start-up), and T1 = time
for one study including start-up. Input = the 16 prepared PNGs per sequence (bowel crop and slicing not included).
Device = what the script picks (CUDA if this job has a GPU). Read-only; temporary CSVs under --tmp.

  python revision_extra/time_infer.py --tag cpu|gpu [--out-dir D] [--hide-bnb]
--hide-bnb (CPU jobs): peft imports bitsandbytes, whose triton kernels fail when no GPU driver is visible; the model does
not use bitsandbytes, so importlib.util.find_spec is told it is absent before the unchanged script runs. The predictions
of every run are compared with the stored seed-42 test predictions (max abs difference recorded).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import pandas as pd

PH9 = "/path/to/code/Phase9_V21"
SYN = "/path/to/data/Phase9_V21"
CKPT = f"{SYN}/checkpoints/heldout_full_img/prod/seed_42"
ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--out-dir", default=f"{SYN}/clean_cd/v3_outcomes")
ap.add_argument("--tmp", default=os.path.expanduser("~/rx_test/a38"))
ap.add_argument("--hide-bnb", action="store_true")
a = ap.parse_args()
out = f"{a.out_dir}/revx_A38_time_{a.tag}.json"
if os.path.exists(out) and os.environ.get("NFULL_OVERWRITE") != "1":
    sys.exit(f"REFUSE: {out} exists")
os.makedirs(a.tmp, exist_ok=True)
te = pd.read_csv(f"{SYN}/data_clean_cd/test.csv", low_memory=False)
res = {"ckpt": CKPT, "tag": a.tag, "host": os.uname().nodename, "hide_bnb": a.hide_bnb, "modalities": {}}
WRAP = ("import sys, runpy, importlib.util as u\n_f = u.find_spec\n"
        "u.find_spec = lambda n, *x, **k: None if n.split('.')[0] == 'bitsandbytes' else _f(n, *x, **k)\n"
        "sys.argv = sys.argv[1:]\nrunpy.run_path(sys.argv[0], run_name='__main__')\n")
pre = [sys.executable, "-c", WRAP] if a.hide_bnb else [sys.executable]
for mod in ("mr", "ct"):
    sub = te[te.modality == mod]
    times = {}
    for n in (1, 21):
        f = f"{a.tmp}/test_{mod}_{n}.csv"; sub.head(n).to_csv(f, index=False)
        times[n] = []
        for rep in range(2):
            t0 = time.time()
            p = subprocess.run(pre + [f"{PH9}/inference/run_inference_v21.py", "--ckpt", f"{CKPT}/best_model.pt",
                                "--data-csv", f, "--modality", mod, "--output", f"{a.tmp}/pred_{mod}_{n}_{rep}.csv",
                                "--scaler", f"{CKPT}/clinical_scaler.joblib"], capture_output=True, text=True)
            dt = time.time() - t0
            assert p.returncode == 0, p.stderr[-2000:]
            dev = [l for l in p.stdout.splitlines() if "device=" in l]
            times[n].append(dt)
            print(mod, n, rep, round(dt, 1), dev[-1] if dev else "", flush=True)
    ref = pd.read_csv(f"{SYN}/predictions/heldout_full_img/prod/seed_42_test_{mod}.csv", dtype={"accession_number": str})
    new = pd.read_csv(f"{a.tmp}/pred_{mod}_21_1.csv", dtype={"accession_number": str})
    m = new.merge(ref, on="accession_number", suffixes=("", "_ref"))
    pc = [c for c in new.columns if c.startswith("pred_")]
    maxdiff = float(max((m[c] - m[f"{c}_ref"]).abs().max() for c in pc))
    print(mod, "max |pred - stored| over", len(m), "studies:", maxdiff, flush=True)
    t1, t21 = min(times[1]), min(times[21])
    res["modalities"][mod] = {"t1_s": t1, "t21_s": t21, "per_study_s": (t21 - t1) / 20, "all_runs": times,
                              "n_compared": int(len(m)), "max_abs_diff_vs_stored": maxdiff, "device_line": dev[-1] if dev else None}
json.dump(res, open(out, "w"), indent=1)
print("WROTE", out, json.dumps(res["modalities"]), flush=True)
