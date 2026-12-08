"""check_a23_convergence.py (11 Nov 2026): reruns A23/A24 (ridge Cox for hazard ratios / PH tests) with warnings ENABLED
(cpu_extra2.py silences them) into a scratch folder, to see whether lifelines reported incomplete convergence in the
enriched-primary run. Read-only on results; compare the scratch JSON with the stored one afterwards."""
import runpy, sys, warnings
warnings.simplefilter("always")
warnings.filterwarnings = lambda *a, **k: None          # keep cpu_extra2.py from silencing warnings
_show = warnings.showwarning
def show(message, category, filename, lineno, file=None, line=None):
    if "onverge" in str(message) or "onverge" in category.__name__:
        print("CONVWARN", category.__name__, str(message)[:160].replace("\n", " "), flush=True)
warnings.showwarning = show
sys.argv = ["cpu_extra2.py", "--only", "A23,A24", "--out-dir", sys.argv[1]]
runpy.run_path("revision_extra/cpu_extra2.py", run_name="__main__")
