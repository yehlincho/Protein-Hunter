"""
protenix_ph/_protenix_run.py — thin driver executed *inside the Protenix env*.

Why this exists instead of calling `protenix predict` directly:

1. **ipSAE needs the full PAE matrix.** Protenix always *computes* it
   (`protenix/model/protenix.py` passes `return_full_data=True` unconditionally), but
   only *writes* `<name>_full_data_sample_<r>.json` when the inference config
   `need_atom_confidence` is True — default False, and the CLI exposes no flag for it
   (`configs/configs_inference.py`). `inference_configs` is a mutable module-level dict
   merged into the run config, so setting it here before calling `inference_jsons`
   turns the dump on. That file carries `token_pair_pae` [N_tok, N_tok] and
   `token_asym_id` [N_tok] — exactly the two inputs ipSAE requires.

2. **`--use_default_params true` silently overrides `--step` and `--cycle`**
   (to 200 / 10 for the base model, see `runner/batch_inference.py::predict`). Passing
   an explicit step through the CLI therefore does nothing. This driver calls
   `inference_jsons` directly so step/cycle are honoured.

Invoked by protenix_ph.folding.ProtenixFolder as a subprocess; not imported by the
ProteinHunter env (which has no `runner` package).
"""

import argparse
import os
import sys

# CUBLAS_WORKSPACE_CONFIG must be set BEFORE torch initialises CUDA — cuBLAS reads it at
# context creation. Protenix's seed_everything sets it too (protenix/utils/seed.py:34) but
# by then the context exists, so torch.use_deterministic_algorithms(True) raises
# "Deterministic behavior was enabled ... but this operation is not deterministic because
# it uses CuBLAS". Setting it here, before any torch import, is what actually works.
if "--deterministic" in sys.argv:
    _i = sys.argv.index("--deterministic")
    if _i + 1 < len(sys.argv) and str(sys.argv[_i + 1]).lower() == "true":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--cycle", type=int, default=10)
    ap.add_argument("--step", type=int, default=200)
    ap.add_argument("--sample", type=int, default=1)
    ap.add_argument("--model_name", default="protenix-v2")
    # protenix 2.0.0 additions. dtype/kernels/cache/fusion are the diffusion-inference
    # optimisations introduced in v1.0.0 (variable caching, kernel fusion, TF32);
    # use_rna_msa needs v1.0.0+ and is meaningful for RNA targets.
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--trimul_kernel", default="cuequivariance")
    ap.add_argument("--triatt_kernel", default="cuequivariance")
    ap.add_argument("--enable_cache", default="true")
    ap.add_argument("--enable_fusion", default="true")
    ap.add_argument("--use_rna_msa", default="false")
    ap.add_argument("--use_msa", default="false")
    ap.add_argument("--full_data", default="true",
                    help="dump <name>_full_data_sample_*.json (needed for ipSAE/ipAE)")
    ap.add_argument("--deterministic", default="false",
                    help="reproducible folds: cudnn.benchmark off + deterministic algos "
                         "(configs.deterministic, default False in configs_base.py)")
    a = ap.parse_args()

    from runner.batch_inference import inference_jsons
    from configs.configs_inference import inference_configs
    from protenix.utils.logger import get_logger  # noqa: F401  (init side effects)

    # the whole point of this driver — see module docstring
    inference_configs["need_atom_confidence"] = str(a.full_data).lower() == "true"
    if str(a.deterministic).lower() == "true":
        inference_configs["deterministic"] = True

    _b = lambda x: str(x).lower() == "true"
    kw = dict(seeds=[int(s) for s in str(a.seeds).split(",") if s.strip()],
              n_cycle=a.cycle, n_step=a.step, n_sample=a.sample,
              model_name=a.model_name)
    # forward the v2-only options when this build accepts them (keeps the driver working
    # against the older 0.5.5 package too, whose signature lacks them)
    import inspect
    sig = inspect.signature(inference_jsons).parameters
    for k, v in (("dtype", a.dtype), ("trimul_kernel", a.trimul_kernel),
                 ("triatt_kernel", a.triatt_kernel),
                 ("enable_cache", _b(a.enable_cache)), ("enable_fusion", _b(a.enable_fusion)),
                 ("use_rna_msa", _b(a.use_rna_msa))):
        if k in sig:
            kw[k] = v
    inference_jsons(a.input, a.out_dir, _b(a.use_msa), **kw)
    return 0


if __name__ == "__main__":
    sys.exit(main())
