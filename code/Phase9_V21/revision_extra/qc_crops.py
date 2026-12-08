"""qc_crops.py - R2.3: material for a blinded visual QC of the bowel localisation (the crop the model receives).

Sample: 100 MR and 100 CT studies drawn at random (numpy seed 20261024) from the production TEST split, stratified by
centre in proportion to its share of that modality's test studies. For each study one contact sheet with the 16 PNGs
the model received (MR: T2 branch; CT: the bowel-cropped CT), 4 x 4 at 224 px, labelled only with a blinded id.
Files:
  sheets/QC_<id>.png        blinded sheets, shuffled MR and CT ids
  rating_form.csv           one row per id, empty columns for the reader
  key_DO_NOT_SHARE.csv      id -> accession, modality, centre (kept apart from the sheets)
Writes $SYN/share/qc_crops_2026_10_24/ (refuses to overwrite). READ-ONLY on the inputs.

  python revision_extra/qc_crops.py       (CPU)
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

SYN = "/path/to/data/Phase9_V21"
SPLIT_TABLE = f"{SYN}/share/imaging_split_table_2026_10_23/imaging_model_split_table.csv"
OUT = f"{SYN}/share/qc_crops_2026_10_24"
N_PER_MOD, SEED, TILE = 100, 20261024, 224


def sheet(img_dir, label):
    fs = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))[:16]
    s = Image.new("RGB", (TILE * 4, TILE * 4 + 28), "black")
    for i, f in enumerate(fs):
        s.paste(Image.open(os.path.join(img_dir, f)).convert("RGB").resize((TILE, TILE)), ((i % 4) * TILE, 28 + (i // 4) * TILE))
    ImageDraw.Draw(s).text((8, 8), label, fill="white")
    return s, len(fs)


def main():
    global OUT
    OUT = os.environ.get("RX_OUT", OUT)            # test runs: scratch dir
    LIMIT = int(os.environ.get("RX_LIMIT", "0"))   # test runs: first N studies
    if os.path.exists(OUT):
        sys.exit(f"REFUSE: {OUT} exists")
    t = pd.read_csv(SPLIT_TABLE, low_memory=False)
    te = t[t.split == "test"].copy()
    te["mod"] = te.modality.astype(str).str.lower()
    if LIMIT:
        globals()["N_PER_MOD"] = LIMIT
    rng = np.random.RandomState(SEED)
    picks = []
    for mod in ("mr", "ct"):
        m = te[te["mod"] == mod]
        share = m.centre.value_counts(normalize=True)
        n_c = (share * globals()["N_PER_MOD"]).round().astype(int)
        n_c.iloc[0] += globals()["N_PER_MOD"] - n_c.sum()                     # fix rounding so each modality has exactly N
        for c, n in n_c.items():
            g = m[m.centre == c]
            picks.append(g.iloc[rng.choice(len(g), min(n, len(g)), replace=False)])
    sel = pd.concat(picks).reset_index(drop=True)
    sel = sel.iloc[rng.permutation(len(sel))].reset_index(drop=True)
    sel["qc_id"] = [f"QC{i + 1:03d}" for i in range(len(sel))]
    os.makedirs(f"{OUT}/sheets")
    n_png = []
    for _, r in sel.iterrows():
        s, n = sheet(r.image_dir, r.qc_id)
        s.save(f"{OUT}/sheets/{r.qc_id}.png"); n_png.append(n)
    sel["n_png"] = n_png
    assert (sel.n_png == 16).all(), "a study without 16 input PNGs"
    sel[["qc_id", "accession_number", "mod", "centre", "vendor", "image_dir"]].to_csv(f"{OUT}/key_DO_NOT_SHARE.csv", index=False)
    form = pd.DataFrame({"qc_id": sel.qc_id})
    for c in ("bowel_in_all_16 (Y/N)", "slices_without_bowel (0-16)", "bowel_cut_at_crop_edge (none/minor/major)",
              "image_quality (ok/poor)", "notes"):
        form[c] = ""
    form.sort_values("qc_id").to_csv(f"{OUT}/rating_form.csv", index=False)
    print(sel.groupby(["mod", "centre"]).size().to_string())
    print("WROTE", OUT, len(sel), "sheets")


if __name__ == "__main__":
    main()
