"""CPU regressions for Beta startup, MPNN calls, and validation routing.

Run from a configured ProteinHunter environment:
    python -m unittest benchmark.test_beta_regressions -v
"""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class BetaRegressions(unittest.TestCase):
    def test_module_startup_preserves_module_and_interpreter_arguments(self):
        env = dict(os.environ)
        env.pop("PH_NO_LD_REEXEC", None)
        env.pop("LD_LIBRARY_PATH", None)
        env["PYTHONPATH"] = str(ROOT)
        for module in ("esmfold2_ph.designer", "boltz_ph.design", "chai_ph.design", "of3_ph.designer"):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-m", module, "--help"], cwd=ROOT,
                    env=env, capture_output=True, text=True, timeout=90,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("usage:", result.stdout.lower())
        result = subprocess.run(
            [sys.executable, "-c", "import esmfold2_ph; print('IMPORT_OK')"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("IMPORT_OK", result.stdout)

    def test_boltz_mpnn_sample_default(self):
        from boltz_ph.design import parse_args
        with mock.patch.object(sys, "argv", ["design.py"]):
            self.assertEqual(parse_args().num_mpnn_samples, 2)

    def test_mpnn_wrappers_use_active_interpreter(self):
        from LigandMPNN.wrapper import LigandMPNNWrapper
        from NAMPNN.wrapper import NAMPNNWrapper
        self.assertEqual(LigandMPNNWrapper().python, sys.executable)
        self.assertEqual(NAMPNNWrapper().python, sys.executable)

    def test_mpnn_script_paths_work_outside_repo_directory(self):
        from LigandMPNN.wrapper import LigandMPNNWrapper
        from NAMPNN.wrapper import NAMPNNWrapper
        old_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as td:
            try:
                os.chdir(td)
                wrappers = [LigandMPNNWrapper(), NAMPNNWrapper("NAMPNN/inference/run.py")]
            finally:
                os.chdir(old_cwd)
        for wrapper in wrappers:
            self.assertTrue(Path(wrapper.run_py).is_absolute())
            self.assertTrue(Path(wrapper.run_py).is_file())

    def test_nampnn_sample_count_chains_and_logits(self):
        import torch
        from NAMPNN.wrapper import NAMPNNWrapper
        seen = []

        def run(cmd, **kwargs):
            seen.append(cmd)
            out = Path(cmd[cmd.index("--out_folder") + 1])
            (out / "seqs").mkdir()
            (out / "seqs" / "design.fa").write_text(
                ">native\nAAAA/TTTT\n>sample1\nac\ngt/tgca\n>sample2\ntgca/acgt\n"
            )
            (out / "stats").mkdir()
            torch.save({"log_probs": torch.zeros((2, 8, 62))}, out / "stats" / "design.pt")
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            pdb = Path(td) / "input.pdb"
            pdb.write_text("END\n")
            with mock.patch("NAMPNN.wrapper.subprocess.run", side_effect=run):
                seqs, logits = NAMPNNWrapper(checkpoint=str(pdb)).run(
                    str(pdb), chains_to_design=["A", "B"], num_samples=2, return_logits=True
                )
        self.assertEqual(seqs, ["acgt/tgca", "tgca/acgt"])
        self.assertEqual(tuple(logits.shape), (8, 62))
        cmd = seen[0]
        self.assertEqual(cmd[cmd.index("--chains_to_design") + 1], "A,B")
        self.assertEqual(cmd[cmd.index("--batch_size") + 1], "2")
        self.assertIn("--save_stats", cmd)
        self.assertNotIn("--return_logits", cmd)

    def test_nampnn_does_not_receive_protein_only_flags(self):
        from boltz_ph.model_utils import design_sequence
        designer = mock.Mock()
        designer.run.return_value = (["acgt/tgca"], None)
        design_sequence(designer, "na_mpnn", "input.pdb", num_samples=2)
        kwargs = designer.run.call_args.kwargs
        self.assertEqual(kwargs["num_samples"], 2)
        self.assertFalse({"omit_AA", "bias_AA", "extra_args", "argmax_decode"} & kwargs.keys())
        with self.assertRaisesRegex(ValueError, "protein"):
            design_sequence(designer, "na_mpnn", "input.pdb", use_argmax=True)

    def test_af3_dna_default_chain_and_explicit_duplex(self):
        from af3_ph.af_utils import build_data_dictionary
        with tempfile.TemporaryDirectory() as td:
            data = json.loads(build_data_dictionary(
                design_protein_length=4, binder_type="dna", binder_sequence="ACGA", output_dir=td
            ))[0]
            self.assertEqual(data["sequences"], [{"dna": {"id": "A", "sequence": "ACGA"}}])
            data = json.loads(build_data_dictionary(
                design_protein_length=4, binder_type="dna", binder_chain="A,B",
                binder_sequence="ACGA", output_dir=td,
            ))[0]
            self.assertEqual([s["dna"]["sequence"] for s in data["sequences"]], ["ACGA", "TCGT"])

    def test_validation_keeps_nucleic_entity(self):
        from validation.esmfold2_validator import ESMFold2Validator
        from validation.af2_validator import AF2Validator
        from validation.chai_validator import ChaiValidator
        with tempfile.TemporaryDirectory() as td:
            for kind in ("dna", "rna"):
                validator = ESMFold2Validator(td, binder_type=kind)
                chains, _ = validator._build_chains("ACGT", "MKV", None, None, None, "dna")
                self.assertEqual(chains[0][2], kind)
                self.assertFalse(validator.compute_apo_rmsd)
                for cls in (AF2Validator, ChaiValidator):
                    with self.assertRaisesRegex(NotImplementedError, "protein"):
                        cls(td, binder_type=kind)

    def test_of3_plddt_selection_uses_normalized_scores(self):
        from utils.unified_output import norm_plddt
        tree = ast.parse((ROOT / "of3_ph" / "designer.py").read_text())
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_metric_ok")
        scope = dict(selection_metric="complex_plddt", _ipsae_like=set(),
                     higher_is_better_metrics=["complex_plddt"], lower_is_better_metrics=[],
                     high_plddt_threshold=0.8, high_iptm_threshold=0.8,
                     high_ipsae_threshold=0.8, norm_plddt=norm_plddt)
        exec(compile(ast.Module(body=[node], type_ignores=[]), "_metric_ok", "exec"), scope)
        for score, expected in ((41.2, False), (91.0, True), (0.91, True), (None, False)):
            scope["metrics"] = {"complex_plddt": score}
            self.assertEqual(scope["_metric_ok"](), expected)

    def test_dna_duplex_summary_preserves_both_strands(self):
        tree = ast.parse((ROOT / "boltz_ph" / "pipeline.py").read_text())
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.If) and any(
            isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "seq_parts" for t in stmt.targets)
            for stmt in n.body
        ))
        recorded = {}
        scope = dict(seq_str="acgt/tgca/MKV", self=types.SimpleNamespace(binder_chain="A,B"),
                     CHAIN_TO_NUMBER={"A": 0, "B": 1}, sample_data_cp={},
                     update_binder_sequence=lambda strand, chain, data: recorded.update({chain: strand}))
        exec(compile(ast.Module(body=node.body, type_ignores=[]), "DNA summary", "exec"), scope)
        self.assertEqual(scope["s_seq"], "ACGT/TGCA")
        self.assertEqual(recorded, {"A": "ACGT", "B": "TGCA"})

    def test_of3_dna_design_excludes_target_chains(self):
        tree = ast.parse((ROOT / "of3_ph" / "designer.py").read_text())
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                    and ast.unparse(n.test) == "binder_type == 'dna'"
                    and any(isinstance(stmt, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "seqs" for t in stmt.targets) for stmt in n.body))
        scope = dict(seqs=["acgt/tgca/MKV"])
        exec(compile(ast.Module(body=node.body, type_ignores=[]), "DNA sequence", "exec"), scope)
        self.assertEqual(scope["seqs"], ["ACGT"])

    def test_msa_cache_corruption_and_refresh(self):
        from utils import msa_cache
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {"PH_MSA_CACHE": td, "PH_MSA_REFRESH": "0"}):
            source, dest = Path(td) / "source.a3m", Path(td) / "dest.a3m"
            source.write_text("<html>502 Bad Gateway</html>")
            msa_cache.store("MKV", source)
            self.assertFalse(msa_cache.lookup("MKV", dest))
            source.write_text(">query\nMKV\n")
            msa_cache.store("MKV", source)
            self.assertTrue(msa_cache.lookup("MKV", dest))
            self.assertEqual(source.read_text(), dest.read_text())
            with mock.patch.dict(os.environ, {"PH_MSA_REFRESH": "1"}):
                self.assertFalse(msa_cache.lookup("MKV", dest))

    def test_af3_template_msa_label(self):
        from validation.af3_validator import AF3Validator
        settings = types.SimpleNamespace(template_path="template.cif", msa_mode="mmseqs")
        self.assertEqual(AF3Validator._determine_validation_mode(settings), "template+mmseqs")
        settings.msa_mode = "single"
        self.assertEqual(AF3Validator._determine_validation_mode(settings), "template")

    def test_of3_preserves_targets_without_explicit_chain_ids(self):
        from of3_ph.folding import build_of3_query
        query = build_of3_query("targets", "ACDE", protein_seqs=["MKV", "KLV"])
        chains = query["queries"]["targets"]["chains"]
        self.assertEqual([c["chain_ids"] for c in chains], [["A"], ["B"], ["C"]])
        self.assertEqual([c["sequence"] for c in chains], ["ACDE", "MKV", "KLV"])
        with self.assertRaisesRegex(ValueError, "counts"):
            build_of3_query("targets", "ACDE", protein_seqs=["MKV", "KLV"], protein_ids=["B"])
        with self.assertRaisesRegex(ValueError, "unique"):
            build_of3_query("targets", "ACDE", protein_seqs=["MKV"], protein_ids=["A"])

    def test_of3_msa_alias_refreshes_when_target_changes(self):
        from of3_ph.folding import process_msa_for_of3
        with tempfile.TemporaryDirectory() as td:
            source = Path(td) / "msa.a3m"
            def process(chain, sequence, folder):
                source.write_text(f">query\n{sequence}\n")
                return source
            with mock.patch("af3_ph.msa.process_msa", side_effect=process):
                dest = process_msa_for_of3("B", "MKV", Path(td))
                self.assertIn("MKV", dest.read_text())
                dest = process_msa_for_of3("B", "ACDEF", Path(td))
                self.assertEqual(dest.read_text(), ">query\nACDEF\n")

    def test_of3_honors_existing_cuda_visible_devices(self):
        tree = ast.parse((ROOT / "of3_ph" / "folding.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "OF3InProcessRunner")
        init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        prefix = []
        for node in init.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                break
            prefix.append(node)
        code = compile(ast.Module(body=prefix, type_ignores=[]), "OF3 GPU selection", "exec")
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-reserved-for-test"}):
            exec(code, {"os": os, "gpu_id": 0})
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-reserved-for-test")
        with mock.patch.dict(os.environ, {}, clear=True):
            exec(code, {"os": os, "gpu_id": 3})
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")

    def test_validators_preserve_parent_gpu_mask(self):
        for name in ("af3_validator.py", "af2_validator.py"):
            with self.subTest(validator=name):
                tree = ast.parse((ROOT / "validation" / name).read_text())
                node = next(n for n in ast.walk(tree) if isinstance(n, ast.Expr)
                            and isinstance(n.value, ast.Call)
                            and ast.unparse(n.value.func) == "os.environ.setdefault"
                            and n.value.args and isinstance(n.value.args[0], ast.Constant)
                            and n.value.args[0].value == "CUDA_VISIBLE_DEVICES")
                code = compile(ast.Module(body=[node], type_ignores=[]), "validation GPU selection", "exec")
                with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "GPU-reserved-for-test"}):
                    exec(code, {"os": os, "gpu_id": 0})
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-reserved-for-test")

    def test_protenix_is_not_a_validation_choice(self):
        result = subprocess.run([sys.executable, "validation/run_validation.py", "--help"],
                                cwd=ROOT, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("protenix", result.stdout.lower())


if __name__ == "__main__":
    unittest.main()
