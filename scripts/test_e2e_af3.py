"""Quick end-to-end smoke test: 1 design, 3 cycles, AF3 validation."""
import os
import subprocess
import sys

boltz_ph_script_path = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "boltz_ph", "design.py")
)

cmd = [
    sys.executable, boltz_ph_script_path,
    "--gpu_id", "0",
    "--name", "e2e_test_af3",
    "--num_designs", "1",
    "--num_cycles", "3",
    "--num_mpnn_samples", "2",
    "--protein_seqs", "FTVTVPKDLYVVEYGSNMTIECKFPVEKQLDLAALIVYWEMEDKNIIQFVHGEEDLKVQHSSYRQRARLLKDQLSLGNAALQITDVKLQDAGVYRCMISYGGADYKRITVKVNK",
    "--msa_mode", "single",
    "--min_protein_length", "50",
    "--max_protein_length", "80",
    "--high_iptm_threshold", "0.5",
    "--validate_with", "af3",
]
subprocess.run(cmd, check=True)
print("\n=== E2E AF3 test complete ===")
