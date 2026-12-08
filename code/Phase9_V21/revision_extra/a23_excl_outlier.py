"""a23_excl_outlier.py (12 Nov 2026) - hazard ratios (A23) and proportional-hazards tests (A24) of the enriched primary
model WITHOUT the one examination whose calprotectin value is a recording error (accession ID_REDACTED_04: median / max
2.6e6 / 5.3e6). These descriptive ridge models z-score every predictor on the full cohort, so that single value inflates
the standard deviation of the two calprotectin columns and distorts their per-SD hazard ratios (0.99, CI 0.98-1.00).
cpu_extra2.py is run unchanged with stage2_common.load_surv() returning the cohort without that examination; warnings are
enabled so that incomplete convergence would be reported. Read-only; writes revx_A23.json / revx_A24.json into the folder
given as the first argument (must not contain them).
  S2_PRIMARY=enriched CROHN_COHORT=labfix CROHN_OUTCOMES_VERSION=v3 python revision_extra/a23_excl_outlier.py <out dir>
"""
import runpy
import sys
import warnings

sys.path.insert(0, "/path/to/code/Phase9_V21/nested_full")
import stage2_common as sc  # noqa: E402

BAD = "ID_REDACTED_04"
_orig = sc.load_surv


def load_surv():
    d = _orig()
    keep = d.accession_number.astype(str).str.strip().str.replace(r"\.0$", "", regex=True) != BAD
    assert int((~keep).sum()) == 1
    return d[keep].reset_index(drop=True)


sc.load_surv = load_surv
warnings.simplefilter("always")
warnings.filterwarnings = lambda *a, **k: None


def show(message, category, filename, lineno, file=None, line=None):
    if "onverge" in str(message) or "onverge" in category.__name__:
        print("CONVWARN", category.__name__, str(message)[:160].replace("\n", " "), flush=True)


warnings.showwarning = show
sys.argv = ["cpu_extra2.py", "--only", "A23,A24", "--out-dir", sys.argv[1]]
runpy.run_path("/path/to/code/Phase9_V21/revision_extra/cpu_extra2.py", run_name="__main__")
