import os
import json
import glob
import tempfile
import subprocess
import torch


class NAMPNNWrapper:
    def __init__(self, run_py="NAMPNN/inference/run.py", python="python"):
        self.run_py = run_py
        self.python = python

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

            checkpoint = os.path.join(
                os.path.abspath(os.path.dirname(self.run_py)),
                "..", "models", "design_model", "s_19137.pt"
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
                cmd += ["--return_logits"]
            if chains_to_design:
                if isinstance(chains_to_design, (list, tuple)):
                    chains_to_design = "".join(chains_to_design)
                cmd += ["--chains_to_design", chains_to_design]

            for k, v in extra_args.items():
                cmd += [k, str(v)]

            result = subprocess.run(cmd, capture_output=True, text=True)

            if return_logits:
                stdout = result.stdout.strip()
                for line in reversed(stdout.split("\n")):
                    if line.startswith("{"):
                        try:
                            data = json.loads(line)
                            S = data["S"]
                            log_probs = data["log_probs"]
                            logits = torch.softmax(
                                torch.tensor(log_probs[0]), dim=-1
                            )
                            return S, logits
                        except Exception as e:
                            raise RuntimeError(f"Failed to parse logits JSON: {e}")
                raise RuntimeError(
                    f"Could not find JSON output in stdout\nSTDOUT:\n{stdout}"
                )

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
            for fa in fastas:
                with open(fa) as f:
                    for line in f:
                        if not line.startswith(">"):
                            sequences.append(line.strip())
            return sequences[1:], None  # skip native (first entry)
