import os
import sys
from pathlib import Path
import glob
import tempfile
import subprocess
import torch


class NAMPNNWrapper:
    def __init__(self, run_py=None, python=None, checkpoint=None):
        run_path = Path(run_py) if run_py else Path(__file__).resolve().parent / "inference" / "run.py"
        if not run_path.is_absolute() and not run_path.exists():
            candidate = Path(__file__).resolve().parents[1] / run_path
            if candidate.exists():
                run_path = candidate
        self.run_py = str(run_path.resolve())
        self.python = python or sys.executable
        self.checkpoint = checkpoint or os.environ.get("NAMPNN_CHECKPOINT")

    def run(
        self,
        pdb_path,
        seed=111,
        model_type="na_mpnn",
        temperature=0.1,
        chains_to_design=None,
        bias_AA="",
        omit_AA="",
        extra_args=None,
        fix_unk=True,
        return_logits=False,
        num_samples=1,
    ):
        """
        Unified Ligand/ProteinMPNN runner.

        Args:
            pdb_path (str): Path to PDB or CIF file.
            seed (int): Random seed.
            model_type (str): 'protein_mpnn', 'ligand_mpnn', 'soluble_mpnn', etc.
            temperature (float): Global temperature (sampling).
            temperature_per_residue (dict): Optional per-residue temp override.
            chains_to_design (str or list): e.g. 'A' or ['A','B'].
            bias_AA (str): Bias residues, e.g. "DE".
            omit_AA (str): Omit residues, e.g. "C".
            extra_args (dict): Additional command-line args.
            fix_unk (bool): Replace 'UNK' with 'GLY'.
            return_logits (bool): If True, return (S, logits) tensors.

        Returns:
            list[str] or (list[str], logits): Generated sequences or model outputs.
        """
        if num_samples < 1:
            raise ValueError("num_samples must be at least 1")
        extra_args = extra_args or {}

        with tempfile.TemporaryDirectory() as tmp:
            # Optionally fix UNK residues
            if fix_unk:
                fixed_path = os.path.join(tmp, os.path.basename(pdb_path))
                with open(pdb_path, "r") as f:
                    content = f.read()
                with open(fixed_path, "w") as f:
                    f.write(content.replace("UNK", "GLY"))
                pdb_path = fixed_path

            checkpoint = self.checkpoint or os.path.join(
                os.path.abspath(os.path.dirname(self.run_py)),
                "..", "models", "design_model", "s_19137.pt"
            )

            if not Path(checkpoint).is_file():
                raise FileNotFoundError(
                    "NA-MPNN weights are missing. Run bash scripts/setup_nampnn_weights.sh "
                    "or set NAMPNN_CHECKPOINT to an existing checkpoint."
                )

            cmd = [
                self.python, self.run_py,
                "--seed", str(seed),
                "--pdb_path", str(os.path.abspath(pdb_path)),
                "--out_folder", tmp,
                "--mode", "design",
                "--model_type", model_type,
                "--temperature", str(temperature),
                "--batch_size", str(num_samples),
                "--checkpoint_na_mpnn", checkpoint,
            ]

            if omit_AA:
                cmd += ["--omit_AA", omit_AA]
            if bias_AA:
                cmd += ["--bias_AA", bias_AA]
            if return_logits:
                cmd += ["--save_stats", "1"]
            if chains_to_design:
                if isinstance(chains_to_design, (list, tuple)):
                    chains_to_design = ",".join(chains_to_design)
                cmd += ["--chains_to_design", chains_to_design]

            for k, v in extra_args.items():
                cmd += [k, str(v)]

            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                raise RuntimeError(
                    f"NAMPNN failed with code {result.returncode}"
                    f"\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
                )

            fastas = glob.glob(os.path.join(tmp, "seqs", "*.fa"))
            if not fastas:
                raise RuntimeError(
                    f"No FASTA found in output folder.\nSTDOUT:\n{result.stdout}"
                )

            sequences = []
            for fa in sorted(fastas):
                records = []
                current = []
                with open(fa) as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith(">"):
                            if current:
                                records.append("".join(current))
                            current = []
                        elif line:
                            current.append(line)
                if current:
                    records.append("".join(current))
                sequences.extend(records[1:])  # native sequence is first in each FASTA
            if not sequences:
                raise RuntimeError("NAMPNN returned no designed sequences")
            logits = None
            if return_logits:
                stats = sorted(glob.glob(os.path.join(tmp, "stats", "*.pt")))
                if not stats:
                    raise RuntimeError("NAMPNN returned no statistics for return_logits=True")
                data = torch.load(stats[0], map_location="cpu", weights_only=True)
                logits = torch.softmax(data["log_probs"][0], dim=-1)
            return sequences, logits
