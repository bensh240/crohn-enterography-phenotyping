"""C of the fully nested OOF risk on the rows of the production TEST split (the 'same examinations in nested' column of
the held-out row). Read-only, prints only. Runs for the default and for the enriched primary (env S2_PRIMARY / CROHN_COHORT)."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
from stage2_common import SYN, COHORT, S2_PRIMARY, load_surv, outcome_arrays, cidx, boot_ci, oof_csv  # noqa: E402
norm = lambda s: s.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
raw = load_surv().reset_index(drop=True); raw["acc"] = norm(raw.accession_number)
oof = pd.read_csv(oof_csv()); assert (norm(oof.accession_number).to_numpy() == raw.acc.to_numpy()).all()
test = set(norm(pd.read_csv(f"{SYN}/data_clean_cd/test.csv", low_memory=False).accession_number))
for o in ("surgery", "steroid", "biologic"):
    e, t = outcome_arrays(raw, o); ok = np.isfinite(t) & (t > 0) & raw.acc.isin(test).to_numpy()
    r = oof[f"risk_{o}_combined9"].to_numpy()[ok]; g = raw.patient_id.astype(str).to_numpy()[ok]
    print(COHORT, S2_PRIMARY, o, "n", int(ok.sum()), "events", int(e[ok].sum()), "C nested on test rows", round(cidx(e[ok], t[ok], r), 6),
          "CI", np.round(boot_ci(e[ok], t[ok], r, g), 4).tolist())
