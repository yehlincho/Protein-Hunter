"""CPU probe: does writing res_type alone leave a hard one-hot in `profile`?

Builds the same batch the cycle-0 prediction builds (PD-L1 target + an 85-residue
random binder, binder chain single-sequence "msa": "empty") and inspects
batch["profile"], batch["res_type"] and batch["deletion_mean"] for the binder rows:

  * with PH_GUMBEL_PROFILE unset  -> the current behaviour
  * with PH_GUMBEL_PROFILE=1      -> the fix

No GPU, no model weights: featurization only.
"""
import os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "boltz_ph"))

import numpy as np
import torch

from boltz.data.parse.schema import parse_boltz_schema
from boltz.data.types import MSA  # noqa: F401  (import check)
from boltz.data import const
from boltz.data.mol import load_canonicals

import model_utils
from model_utils import get_batch, sample_seq

PDL1 = ("FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLL"
        "KDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK")
CCD = Path("~/.boltz/mols").expanduser()

rng = np.random.default_rng(0)
binder_seq = sample_seq(85, seq_type="protein", exclude_P=True, frac_X=0.0)
print("binder init sequence:", binder_seq)

data = {"sequences": [
    {"protein": {"id": ["A"], "sequence": binder_seq, "msa": "empty"}},
    {"protein": {"id": ["B"], "sequence": PDL1, "msa": "empty"}},
]}

ccd_lib = load_canonicals(str(CCD))


def build(profile_flag):
    os.environ["PH_GUMBEL_SCALE"] = "1.5"
    os.environ["PH_GUMBEL_SEED"] = "7"
    os.environ["PH_GUMBEL_OMIT"] = "C"
    if profile_flag:
        os.environ["PH_GUMBEL_PROFILE"] = "1"
    else:
        os.environ.pop("PH_GUMBEL_PROFILE", None)
    target = parse_boltz_schema("probe", data, ccd_lib, CCD, boltz_2=True)
    batch, _ = get_batch(target, CCD, ccd_lib, boltz_model_version="boltz2")
    os.environ.pop("PH_GUMBEL_SCALE", None)
    os.environ.pop("PH_GUMBEL_PROFILE", None)
    return batch


def report(tag, b):
    sel = b["asym_id"] == 0
    rt, pr = b["res_type"].float(), b["profile"].float()
    dm = b["deletion_mean"].float()
    print(f"\n--- {tag} ---")
    print(f"res_type {tuple(rt.shape)} {rt.dtype}   profile {tuple(pr.shape)} "
          f"deletion_mean {tuple(dm.shape)}   binder tokens={int(sel.sum())}")
    print(f"binder res_type  max-per-pos mean={rt[sel].max(-1).values.mean():.4f} "
          f"(1.0 => hard one-hot)   nonzero/pos={float((rt[sel]>1e-6).sum(-1).float().mean()):.2f}")
    print(f"binder profile   max-per-pos mean={pr[sel].max(-1).values.mean():.4f} "
          f"nonzero/pos={float((pr[sel]>1e-6).sum(-1).float().mean()):.2f}")
    print(f"binder |profile - res_type| max = {float((pr[sel]-rt[sel]).abs().max()):.6f}")
    # what sequence is the profile asserting?
    argmax_tok = pr[sel].argmax(-1).tolist()
    toks = {v: k for k, v in const.token_ids.items()}
    import boltz.data.const as C
    three2one = {v: k for k, v in C.prot_letter_to_token.items()} if hasattr(C, "prot_letter_to_token") else {}
    s = "".join(three2one.get(toks[t], "?") for t in argmax_tok)
    print(f"profile argmax sequence: {s}")
    print(f"  == random init sequence? {s == binder_seq}")
    print(f"binder deletion_mean: max|.|={float(dm[sel].abs().max()):.6g}  "
          f"mean={float(dm[sel].mean()):.6g}")
    tsel = ~sel
    print(f"TARGET profile max-per-pos mean={pr[tsel].max(-1).values.mean():.4f} "
          f"(untouched check)")
    return pr.clone(), rt.clone()


pa, ra = report("ARM A  res_type only (current default)", build(False))
pb, rb = report("ARM B  res_type + profile (PH_GUMBEL_PROFILE=1)", build(True))

selA = build.__self__ if False else None
print("\nTarget rows identical between arms:", bool(torch.allclose(pa[85:], pb[85:])))
print("res_type identical between arms:    ", bool(torch.allclose(ra, rb)))
