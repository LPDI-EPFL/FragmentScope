import argparse

import os
import sys
import pandas as pd
import subprocess
import tempfile

from rdkit import Chem
from plip.structure.preparation import PDBComplex
from tqdm import tqdm

from pdb import set_trace


p = argparse.ArgumentParser()
p.add_argument('--ligands', action='store', type=str,  required=True)
p.add_argument('--chains_protonated', action='store', type=str,  required=True)
p.add_argument('--interactions_filtered', action='store', type=str,  required=True)
p.add_argument('--output_dir', action='store', type=str,  required=True)
p.add_argument('--job_id', action='store', type=int,  required=False, default=1)
p.add_argument('--n_jobs', action='store', type=int,  required=False, default=1)

args = p.parse_args()


def profile(complex_file):
    mol = PDBComplex()
    mol.load_pdb(complex_file)
    mol.analyze()

    longnames = [x.longname for x in mol.ligands]
    bsids = [':'.join([x.hetid, x.chain, str(x.position)]) for x in mol.ligands]
    indices = [j for j, x in enumerate(longnames) if x == 'UNL']

    if len(indices) > 1:
        set_trace()

    if len(indices) == 0:
        print(complex_file)
        return None

    bsid = bsids[0]
    interactions = mol.interaction_sets[bsid]

    interacting_atoms = {}

    for hydrophobic in interactions.hydrophobic_contacts:
        interacting_atoms.setdefault('hydrophobic', []).append(hydrophobic.ligatom.idx)

    for hbond in interactions.all_hbonds_ldon:
        interacting_atoms.setdefault('hbond_donor', []).append(hbond.d.idx)

    for hbond in interactions.all_hbonds_pdon:
        interacting_atoms.setdefault('hbond_acceptor', []).append(hbond.a.idx)

    for pistack in interactions.pistacking:
        for atom in pistack.ligandring.atoms:
            interacting_atoms.setdefault('pistack', []).append(atom.idx)

    for halogen_bond in interactions.halogen_bonds:
        interacting_atoms.setdefault('halogen_bond_donor', []).append(halogen_bond.don.x.idx)

    for sb in interactions.saltbridge_lneg:
        for atom in sb.negative.atoms:
            interacting_atoms.setdefault('saltbridge_lneg', []).append(atom.idx)

    for sb in interactions.saltbridge_pneg:
        for atom in sb.positive.atoms:
            interacting_atoms.setdefault('saltbridge_pneg', []).append(atom.idx)

    return interacting_atoms


ligands_path = args.ligands
chains_path = args.chains_protonated
table_path = args.interactions_filtered
output_path = f'{args.output_dir}/plip_{args.job_id}.csv'
os.makedirs(args.output_dir, exist_ok=True)

table = pd.read_csv(table_path)
print(f'Going to profile {len(table)} complexes with {args.n_jobs} jobs. Current job ID is {args.job_id}')
print(f'Results will be saved to {output_path}')

results = []
for i, (pdb, chain) in enumerate(tqdm(table[['pdb', 'chain']].drop_duplicates().values)):
    if i % args.n_jobs != args.job_id:
        continue

    pdb_path = f'{chains_path}/{pdb}_{chain}.pdb'
    sdf_path = f'{ligands_path}/{pdb}.sdf'
    relevant_ligands = table[(table.pdb == pdb) & (table.chain == chain)].ligand.unique()
    relevant_ligands = set(relevant_ligands)

    for mmol in Chem.SDMolSupplier(sdf_path):
        ligand_name = mmol.GetProp('_Name')
        if ligand_name in relevant_ligands:
            with tempfile.TemporaryDirectory() as tmpdirname:
                temp_ligand_path = f'{tmpdirname}/ligand.pdb'
                temp_merge_path = f'{tmpdirname}/merged.pdb'
                temp_merge_path_2 = f'{tmpdirname}/merged_2.pdb'
                Chem.MolToPDBFile(mmol, temp_ligand_path)
                subprocess.run(f'pdb_merge {pdb_path} {temp_ligand_path} > {temp_merge_path}', shell=True)
                subprocess.run(f"sed '/END/d' {temp_merge_path} > {temp_merge_path_2}", shell=True)
                subprocess.run(f"sed '/COMPND/d' {temp_merge_path_2} > {temp_merge_path}", shell=True)

                plip_data = profile(temp_merge_path)
                plip_data = {k: ','.join(map(str, v)) for k, v in plip_data.items()}

                results.append({
                    'pdb': pdb,
                    'chain': chain,
                    'ligand': ligand_name,
                    **plip_data,
                })

pd.DataFrame(results).to_csv(output_path, index=False)
