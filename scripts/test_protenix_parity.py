"""
Regression tests for protenix_ph — parity with the other ProteinHunter backends.

Fast (no GPU, seconds). Covers every trap found while wiring Protenix in:

  T1  metric-key contract      protenix emits a superset of what the shared pipeline reads
  T2  pLDDT scale              Protenix's top-level plddt is 0-100; must be normalised
  T3  no phantom PAE key       summary has no chain_pair_pae_min; ipAE must come from full_data
  T4  ipSAE parity             same scorer/result as af3 + boltz on the same PAE
  T5  ipSAE from full_data     token_pair_pae + token_asym_id -> real ipsae/ipae
  T6  interface pLDDT          non-None on a real bound complex, 0-1 scale
  T7  summary column parity    cycle_i_* column set matches boltz_ph
  T8  0.0 vs missing           a genuine 0.0 survives; an uncomputable metric is NaN
  T9  CLI flag parity          all core flags shared with boltz/esmfold2 are present
  T10 driver correctness       _protenix_run.py enables need_atom_confidence

Usage:
  conda run -n proteinhunter python scripts/test_protenix_parity.py
  python scripts/test_protenix_parity.py --gpu 2      # also runs one live fold
"""

import argparse
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  {'PASS' if cond else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))
    return cond


# A real Protenix summary_confidence json (2-chain complex), verbatim from a live run.
REAL_SUMMARY = {
    "plddt": 54.00168228149414,               # NOTE: 0-100 scale
    "gpde": 2.1559717655181885,
    "ptm": 0.39630284905433655,
    "iptm": 0.21263210475444794,
    "chain_gpde": [1.3653064966201782, 1.5885075330734253],
    "chain_pair_gpde": [[0.0, 5.454108715057373], [5.454108715057373, 0.0]],
    "chain_ptm": [0.3220882713794708, 0.4527626037597656],
    "chain_iptm": [0.21263210475444794, 0.21263210475444794],
    "chain_pair_iptm": [[0.0, 0.21263210475444794], [0.21263210475444794, 0.0]],
    "chain_plddt": [0.48263320326805115, 0.5702125430107117],   # 0-1 scale
    "chain_pair_plddt": [[0.0, 0.5400168299674988], [0.5400168299674988, 0.0]],
    "has_clash": False,
    "disorder": 0.0,
    "ranking_score": 0.24936625361442566,
    "num_recycles": 10,
}


def make_full_data(n_a=40, n_b=60, seed=0):
    """Synthetic full_data in Protenix's schema: token_pair_pae + token_asym_id."""
    rng = np.random.default_rng(seed)
    n = n_a + n_b
    pae = rng.uniform(2.0, 25.0, size=(n, n))
    pae = (pae + pae.T) / 2.0
    np.fill_diagonal(pae, 0.5)
    # make the interface partly confident so ipSAE is non-trivial
    pae[:n_a, n_a:] *= 0.35
    pae[n_a:, :n_a] = pae[:n_a, n_a:].T
    return {"token_pair_pae": pae.tolist(),
            "token_asym_id": ([0] * n_a) + ([1] * n_b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=None, help="also run one live fold on this GPU")
    args = ap.parse_args()

    from protenix_ph.folding import ProtenixFolder, ProtenixResult

    print("\nT1  metric-key contract")
    src = (ROOT / "esmfold2_ph" / "pipeline.py").read_text()
    consumed = set(re.findall(r'(?:sm|m0|am)(?:\.get\(|\[)"(\w+)"', src))
    emitted = set(ProtenixFolder.extract_metrics(ProtenixResult(None, None, 1)))
    missing = sorted(c for c in consumed if c not in emitted)
    check("protenix emits every key the shared pipeline reads", not missing, f"missing={missing}")

    print("\nT2  pLDDT scale normalisation (0-100 -> 0-1)")
    m = ProtenixFolder.extract_metrics(ProtenixResult("/x.cif", REAL_SUMMARY, 1))
    check("complex pLDDT in [0,1]", 0.0 <= m["plddt"] <= 1.0, f"{m['plddt']:.4f}")
    check("complex pLDDT == plddt/100", abs(m["plddt"] - 0.5400168) < 1e-4, f"{m['plddt']:.6f}")
    check("binder pLDDT in [0,1]", 0.0 <= m["binder_plddt"] <= 1.0, f"{m['binder_plddt']:.4f}")
    check("iPTM taken from the chain pair, not the global mean",
          abs(m["iptm"] - 0.21263210) < 1e-6, f"{m['iptm']:.6f}")

    print("\nT3  no phantom chain_pair_pae_min")
    check("Protenix summary really has no chain_pair_pae_min",
          "chain_pair_pae_min" not in REAL_SUMMARY)
    check("i_pae is None without full_data (not silently 0)", m["i_pae"] is None)
    check("i_gpde reported under its own name", m["i_gpde"] is not None, f"{m['i_gpde']:.3f}")

    print("\nT4  ipSAE parity with af3 / boltz")
    fd = make_full_data()
    pae = np.asarray(fd["token_pair_pae"])[None, ...]
    asym = np.asarray(fd["token_asym_id"])
    from esmfold2_ph.model_utils import ipSAE as esm_ipsae
    e = esm_ipsae(num_tokens=len(asym), asym_ids=asym, full_pae=pae)
    boltz_src = (ROOT / "boltz_ph" / "pipeline.py").read_text()
    af3_src = (ROOT / "af3_ph" / "metrics.py").read_text()

    def fn_src(text):
        """Body of the top-level ipSAE def, up to the next top-level statement."""
        i = text.index("def ipSAE(")
        rest = text[i:]
        m = re.search(r"\n(?=\S)", rest[10:])          # next line starting at column 0
        body = rest[:10 + m.start()] if m else rest
        return re.sub(r"#.*", "", re.sub(r"\s+", " ", body)).strip()
    check("af3 and boltz ipSAE are byte-identical", fn_src(af3_src) == fn_src(boltz_src))
    try:
        from af3_ph.metrics import ipSAE as af3_ipsae
        a = af3_ipsae(num_tokens=len(asym), asym_ids=asym, full_pae=pae)
        agree = all(abs(x[0, 0, 1] - y[0, 0, 1]) < 1e-12 for x, y in zip(e, a))
        check("esmfold2 ipSAE == af3 ipSAE numerically", agree,
              f"{e[0][0,0,1]:.6f} vs {a[0][0,0,1]:.6f}")
    except Exception as exc:
        check("af3 ipSAE importable (pyrosetta env)", False, type(exc).__name__)

    print("\nT5  ipSAE + ipAE from full_data")
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "x_full_data_sample_0.json"
        fp.write_text(json.dumps(fd))
        got = ProtenixFolder._ipsae_from_full_data(str(fp))
        ipsae, _, _, _, i_pae = got
        check("ipsae computed (not None)", ipsae is not None, f"{ipsae}")
        check("ipsae in [0,1]", ipsae is not None and 0.0 <= ipsae <= 1.0, f"{ipsae}")
        check("i_pae computed, in Angstroms", i_pae is not None and 0 < i_pae < 40, f"{i_pae}")
        # full_data is deleted after parsing unless kept
        fp.write_text(json.dumps(fd))
        r = ProtenixResult("/x.cif", REAL_SUMMARY, 1, full_data_path=str(fp))
        m2 = ProtenixFolder.extract_metrics(r, keep_full_data=False)
        check("ipsae reaches extract_metrics", m2["ipsae"] is not None, f"{m2['ipsae']}")
        check("i_pae reaches extract_metrics", m2["i_pae"] is not None, f"{m2['i_pae']}")
        check("full_data deleted after parsing (disk)", not fp.exists())

    print("\nT6  interface pLDDT on a real bound complex")
    from esmfold2_ph.model_utils import interface_plddt
    cifs = sorted((Path.home() / "BoltzHunter" / "best_designs").glob("*.cif"))
    if cifs:
        vals = [interface_plddt(str(c), "A") for c in cifs[:3]]
        ok = all(v is not None and 0.0 <= v <= 1.0 for v in vals)
        check("interface pLDDT non-None and 0-1 on known complexes", ok,
              ", ".join("n/a" if v is None else f"{v:.3f}" for v in vals))
    else:
        check("BoltzHunter/best_designs available", False, "no cifs found")

    print("\nT7  summary column parity with boltz")
    def cycle_cols(text):
        i = text.index("def _save_summary_metrics")
        blk = text[i:i + 1600]
        return set(re.findall(r'f"cycle_\{i\}_(\w+)"', blk))
    b = cycle_cols(boltz_src)
    p = cycle_cols((ROOT / "esmfold2_ph" / "pipeline.py").read_text())
    check("cycle_i_* column set matches boltz", b == p, f"boltz-only={sorted(b-p)} ours-only={sorted(p-b)}")

    print("\nT8  a genuine 0.0 stays distinguishable from missing")
    from esmfold2_ph.pipeline import _keep
    check("_keep(0.0) == 0.0", _keep(0.0) == 0.0)
    check("_keep(None) is NaN", math.isnan(_keep(None)))

    print("\nT9  CLI flag parity")
    def flags(p):
        t = (ROOT / p).read_text()
        return {f.replace("-", "_").lstrip("_")
                for mm in re.finditer(r'add_argument\(\s*((?:"[^"]+"\s*,\s*)*"[^"]+")', t)
                for f in re.findall(r'"(--[\w\-]+)"', mm.group(1))}
    core = ["name", "gpu_id", "num_designs", "num_cycles", "num_mpnn_samples", "save_dir",
            "binder_type", "seq", "percent_X", "protein_seqs", "ligand_smiles", "ligand_ccd",
            "nucleic_seq", "nucleic_type", "validate_with", "high_iptm_threshold",
            "high_plddt_threshold", "mpnn_seed", "temperature"]
    pf = flags("protenix_ph/designer.py")
    miss = [c for c in core if c not in pf]
    check(f"all {len(core)} core flags present", not miss, f"missing={miss}")

    print("\nT10 driver enables the full-data dump")
    drv = (ROOT / "protenix_ph" / "_protenix_run.py").read_text()
    check("driver sets need_atom_confidence", 'inference_configs["need_atom_confidence"]' in drv)
    check("driver calls inference_jsons directly (honours step/cycle)",
          "inference_jsons(" in drv)

    print("\nT11 warm weights + determinism wiring")
    fold_src = (ROOT / "protenix_ph" / "folding.py").read_text()
    drv2 = (ROOT / "protenix_ph" / "_protenix_run.py").read_text()
    check("in-process (warm weights) path exists", "_build_runner" in fold_src and
          "_fold_in_process" in fold_src)
    check("auto-detects the protenix interpreter", "_can_run_in_process" in fold_src)
    check("in-process output path differs from subprocess (dump_dir is baked at init)",
          "out_root = self.work_dir if self.in_process else wd" in fold_src)
    check("in-process failure falls back to subprocess", "self.in_process = False" in fold_src)
    # CUBLAS_WORKSPACE_CONFIG must reach the process BEFORE CUDA init, else
    # torch.use_deterministic_algorithms(True) raises at fold time.
    check("driver sets CUBLAS_WORKSPACE_CONFIG before importing torch",
          "CUBLAS_WORKSPACE_CONFIG" in drv2 and
          drv2.index("CUBLAS_WORKSPACE_CONFIG") < drv2.index("from runner.batch_inference"))
    check("subprocess path passes CUBLAS_WORKSPACE_CONFIG to the child",
          'env.setdefault("CUBLAS_WORKSPACE_CONFIG"' in fold_src)
    check("in-process determinism fails fast when the env var is missing",
          "requires CUBLAS_WORKSPACE_CONFIG to be" in fold_src)

    print("\nT12 RNG isolation (in-process must not reseed the caller)")
    fold_src2 = (ROOT / "protenix_ph" / "folding.py").read_text()
    check("snapshots python RNG before infer_predict", "_py_state = _random.getstate()" in fold_src2)
    check("restores python RNG in a finally block",
          "_random.setstate(_py_state)" in fold_src2 and
          fold_src2.index("finally:") < fold_src2.index("_random.setstate(_py_state)"))
    check("restores numpy RNG", "_np.random.set_state(_np_state)" in fold_src2)
    check("restores torch RNG", "_torch.random.set_rng_state(_torch_state)" in fold_src2)
    # the failure this guards: protenix's seed_everything resets the global RNG, which the
    # pipeline's sample_seq() draws from -> every design after the first gets the same seed
    import random as _r
    from esmfold2_ph.model_utils import sample_seq
    _r.seed(4242)
    a = [sample_seq(40, frac_X=0.9) for _ in range(4)]
    _r.seed(4242)
    b = []
    for _ in range(4):
        b.append(sample_seq(40, frac_X=0.9))
        st = _r.getstate(); _r.seed(1); _r.setstate(st)   # reseed + restore, as the fix does
    check("seeds stay distinct when RNG state is restored", len(set(b)) == 4 and a == b,
          f"{len(set(b))}/4 unique")

    if args.gpu is not None:
        print(f"\nT11 live fold on GPU {args.gpu}")
        folder = ProtenixFolder(gpu_id=args.gpu, step=20, use_msa=False,
                                work_dir=tempfile.mkdtemp(), full_data=True,
                                keep_full_data=True, timeout=1500)
        folder.initialize()
        res = folder.fold([["GXAXXXXHXXXXXXXXXXXXXVAXCXXXXXXXYWDXXEXX", "A", "protein", {}],
                           ["FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQH", "B", "protein", {}]])
        check("live fold produced a cif", res.ok)
        check("live fold dumped full_data", res.full_data_path is not None)
        if res.ok:
            lm = ProtenixFolder.extract_metrics(res, keep_full_data=True)
            check("live ipsae non-None", lm["ipsae"] is not None, f"{lm['ipsae']}")
            check("live i_pae non-None", lm["i_pae"] is not None, f"{lm['i_pae']}")
            check("live pLDDT in [0,1]", 0.0 <= lm["plddt"] <= 1.0, f"{lm['plddt']:.4f}")

    print("\n" + "=" * 62)
    print(f"{len(PASS)} passed, {len(FAIL)} failed")
    if FAIL:
        for f in FAIL:
            print("  FAILED:", f)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
