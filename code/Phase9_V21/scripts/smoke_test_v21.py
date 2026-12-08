"""
smoke_test_v21.py - validate V21 training code WITHOUT a full run
================================================================
Checks the three things most likely to break before we sbatch:
  1. V21UnifiedMIL builds (DINOv3 backbone + LoRA + token/FiLM/DSBN conditioning).
  2. V20 warm-start loads into it (submodule names match -> most weights load, only
     conditioning params are 'missing').
  3. A forward pass runs for BOTH modalities (MR id=0, CT id=1) and outputs are finite,
     shape (B, 10).

Small (B=1, S=2) so it runs in seconds on CPU; uses GPU if available.
Run on argus01:  python scripts/smoke_test_v21.py
"""

import os
import sys
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "training"))
import train_mil_v21 as t  # noqa: E402


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    print("Building V21UnifiedMIL (conditioning=dsbn)...")
    model = t.V21UnifiedMIL(num_labels=t.NUM_LABELS, hidden_dim=t.HIDDEN_DIM,
                            dropout=0.0, modality_dropout=0.0,
                            clinical_dim=t.CLINICAL_DIM, conditioning="dsbn").to(device)

    print("Warm-starting from V20...")
    t.warm_start(model, t.V20_CKPT)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"params: trainable {trainable:,} / total {total:,} ({100*trainable/total:.2f}%)")
    # conditioning params present?
    cond = sum(p.numel() for n, p in model.named_parameters()
               if n.startswith(("mod_token", "film", "dsbn")))
    print(f"conditioning params (token+film+dsbn): {cond:,}")

    model.eval()
    B, S = 1, 2
    t2 = torch.randn(B, S, 3, 224, 224, device=device)
    t1 = torch.randn(B, S, 3, 224, 224, device=device)
    has_t1 = torch.ones(B, device=device)
    clin = torch.randn(B, t.CLINICAL_DIM, device=device)

    ok = True
    for mod_id, name in [(0, "MR"), (1, "CT")]:
        mids = torch.tensor([mod_id], device=device)
        with torch.no_grad():
            out = model(t2, t1, has_t1, mids, clinical=clin)
        finite = torch.isfinite(out).all().item()
        shape_ok = tuple(out.shape) == (B, t.NUM_LABELS)
        ok = ok and finite and shape_ok
        print(f"  {name}: out shape {tuple(out.shape)} (expect ({B},{t.NUM_LABELS}))  finite={finite}")

    print("\nSMOKE TEST:", "PASS ✅" if ok else "FAIL ❌")


if __name__ == "__main__":
    main()
