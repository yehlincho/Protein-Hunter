## ADVANCED: Input your Boltz Yaml file here
import yaml
with open("/home/jupyter-yehlin/ProteinHunter/example/yaml/2WH6.yaml", "r") as f:
    data = yaml.safe_load(f)

if data["constraints"]:
    no_pocket = False
    # Get the contacts as a list of (chain, residue number) pairs
    contacts = data["constraints"][0]["pocket"]["contacts"]
    args.protein_chain_ids = list({chain for chain, _ in contacts})
    # Build chain-wise contact residue lists
    from collections import defaultdict
    chain_residues = defaultdict(list)
    for chain, resi in contacts:
        chain_residues[chain].append(str(resi))
    # Join residue numbers by comma, separate chains by |
    args.contact_residues = "|".join(
        ",".join(chain_residues[chain]) for chain in sorted(chain_residues)
    )
else:
    args.no_pocket = True
    args.protein_chain_ids = set(data["sequences"][0]["protein"]["id"])

print(args.contact_residues)
print(args.protein_chain_ids)
