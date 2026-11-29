"""Thin wrapper around the HBDesigner CLI for optional H-bond network refinement."""

import os
import shutil
import subprocess
from pathlib import Path

import gemmi


class HBDesignerWrapper:
    """
    Calls `run_hbdesigner` (from the RosettaCommons/HBDesigner package) on a
    predicted complex PDB and returns the top redesigned binder sequence.

    If HBDesigner is not installed the wrapper silently disables itself so the
    rest of the pipeline is unaffected.
    """

    def __init__(
        self,
        gpu_id: int = 0,
        n_samples: int = 100,
        top_k: int = 1,
        n_res: int = 3,
    ):
        self.gpu_id = gpu_id
        self.n_samples = n_samples
        self.top_k = top_k
        self.n_res = n_res
        self._available = shutil.which("run_hbdesigner") is not None
        if not self._available:
            print(
                "[HBDesigner] run_hbdesigner not found in PATH — "
                "HBDesigner refinement disabled (install with: pip install hbdesigner)"
            )

    @property
    def available(self) -> bool:
        return self._available

    def _extract_sequence(self, pdb_path: str, chain_id: str) -> str:
        try:
            st = gemmi.read_structure(str(pdb_path))
            polymer = st[0][chain_id].get_polymer()
            seq = "".join(
                gemmi.find_tabulated_residue(r.name).one_letter_code for r in polymer
            )
            return seq.replace("?", "")
        except Exception as e:
            print(f"[HBDesigner] Could not extract sequence from {pdb_path}: {e}")
            return ""

    def run(
        self,
        pdb_path: str,
        binder_chain: str = "A",
        out_dir: str = None,
    ):
        """
        Run HBDesigner on a complex PDB.

        Parameters
        ----------
        pdb_path : str
            Path to the predicted complex PDB (binder + target).
        binder_chain : str
            Chain ID of the binder to redesign (default "A").
        out_dir : str | None
            Directory for HBDesigner output files.

        Returns
        -------
        (sequence, pdb_path) tuple, or None if HBDesigner failed / unavailable.
        """
        if not self._available:
            return None

        pdb_path = Path(pdb_path)
        if not pdb_path.exists():
            print(f"[HBDesigner] Input PDB not found: {pdb_path}")
            return None

        out_dir = Path(out_dir) if out_dir else pdb_path.parent / "hbdes_output"
        out_dir.mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_id)

        cmd = [
            "run_hbdesigner",
            "--pdb", str(pdb_path),
            "--sel_chains", binder_chain,
            "--n_samples", str(self.n_samples),
            "--top_k", str(self.top_k),
            "--n_res", str(self.n_res),
            "--out_dir", str(out_dir),
        ]

        print(f"[HBDesigner] Designing H-bond network on chain {binder_chain} of {pdb_path.name}")
        result = subprocess.run(cmd, capture_output=True, text=True, env=env)

        if result.returncode != 0:
            print(f"[HBDesigner] Failed (returncode={result.returncode}): {result.stderr[:300]}")
            return None

        # Pick the best output PDB — prefer a CSV-ranked result if available
        best_pdb = self._pick_best_pdb(out_dir)
        if best_pdb is None:
            print("[HBDesigner] No output PDB files found")
            return None

        seq = self._extract_sequence(str(best_pdb), binder_chain)
        if not seq:
            return None

        print(f"[HBDesigner] Top design: {best_pdb.name} (len={len(seq)})")
        return seq, str(best_pdb)

    def _pick_best_pdb(self, out_dir: Path):
        """Return the top-ranked output PDB, using CSV ranking when available."""
        pdbs = sorted(out_dir.glob("*.pdb"))
        if not pdbs:
            return None

        # If HBDesigner wrote a summary CSV, use rank column to pick best
        csvs = list(out_dir.glob("*.csv"))
        if csvs:
            try:
                import pandas as pd
                df = pd.read_csv(csvs[0])
                rank_col = next(
                    (c for c in df.columns if "rank" in c.lower() or "score" in c.lower()), None
                )
                if rank_col and "pdb" in df.columns:
                    df = df.sort_values(rank_col)
                    top_name = df.iloc[0]["pdb"]
                    candidate = out_dir / top_name
                    if candidate.exists():
                        return candidate
            except Exception:
                pass

        return pdbs[0]
