import argparse
import json
import os
import numpy as np
import pandas as pd
import prody

from rdkit import rdBase, RDLogger
from rdkit.Chem import AllChem
from tqdm import tqdm

from const import ALLOWED_PROTEIN_ATOMS, ALLOWED_PROTEIN_RESIDUES

from pdb import set_trace


def is_valid_chain(chain):
    for atom in chain:
        if atom.getElement() not in ALLOWED_PROTEIN_ATOMS:
            return False
        if atom.getResname() not in ALLOWED_PROTEIN_RESIDUES:
            return False
    return True


def clean_and_split_protein(in_pdb_path, pdb_code=None):
    data = prody.parsePDB(in_pdb_path)
    csid = data.getACSIndex()

    protein = data.select('not water and protein and heavy')

    if protein is None:
        print(f'{pdb_code}: protein is None')
        return dict(), dict(), csid

    valid_chains = dict()
    for chid in set(protein.getChids()):
        chain = protein.select(f'chain {chid}')
        if is_valid_chain(chain):
            valid_chains[chid] = chain

    return valid_chains, csid


def set_single_bonds(mol):
    for bond in mol.GetBonds():
        bond.SetBondType(AllChem.BondType.SINGLE)
    return mol


def compute_interactions(chains, in_ligand_path, in_ligand_smi, affinity):
    try:
        supp = AllChem.SDMolSupplier(in_ligand_path, sanitize=False)
        assert len(supp) == 1
        ligand = set_single_bonds(supp[0])
        ligand = AllChem.RemoveAllHs(ligand)
        template = AllChem.MolFromSmiles(in_ligand_smi)
        ligand = AllChem.AssignBondOrdersFromTemplate(template, ligand)
        AllChem.SanitizeMol(ligand)
    except Exception as e:
        print(f'Could not match SMILES template for {in_ligand_path}: {e}')
        supp = AllChem.SDMolSupplier(in_ligand_path, sanitize=False)
        assert len(supp) == 1
        AllChem.SanitizeMol(ligand)
        ligand = AllChem.RemoveAllHs(ligand)

    assert len(AllChem.GetMolFrags(ligand)) == 1
    ligand_coords = ligand.GetConformer().GetPositions()

    chains_to_save = set()
    interactions = []
    for chid, chain in chains.items():
        chain_coords = chain.getCoords()
        distances = np.linalg.norm(ligand_coords[None, :, :] - chain_coords[:, None, :], axis=-1)
        contacts = (distances <= 5.).any(axis=0).sum()  # Number of ligand atoms in contact
        num_atoms = ligand.GetNumAtoms()
        assert contacts <= num_atoms

        if contacts > 0:
            chains_to_save.add(chid)
            interactions.append({
                'chain': chid,
                'affinity': affinity,
                'n_contact_atoms': contacts,
                'n_atoms': num_atoms,
            })

    return ligand, chains_to_save, interactions


def process(pdbbind_dir, out_chains_dir, out_ligands_dir, out_interactions_table, enable_resume):
    os.makedirs(out_chains_dir, exist_ok=True)
    os.makedirs(out_ligands_dir, exist_ok=True)

    processed_pdb_codes = set()
    interactions_table = None
    if enable_resume and os.path.exists(out_interactions_table):
        interactions_table = pd.read_csv(out_interactions_table)
        processed_pdb_codes = set(interactions_table.pdb.unique().tolist())
        print(f'Found {len(processed_pdb_codes)} files processed')

    data_dir = os.path.join(pdbbind_dir, 'pdb_files')
    affinities_path = os.path.join(pdbbind_dir, 'metadata', 'affinities.json')
    smiles_path = os.path.join(pdbbind_dir, 'metadata', 'lig_smiles.json')
    with open(affinities_path) as f:
        affinities = json.load(f)
    with open(smiles_path) as f:
        smiles = json.load(f)

    all_interactions = []
    for pdb_code in tqdm(list(affinities.keys())):
        # For decoding-surface fingerprint use this line:
        # in_pdb_path = os.path.join(data_dir, pdb_code, f'{pdb_code}_protein.pdb')
        in_pdb_path = os.path.join(data_dir, pdb_code, f'{pdb_code}.pdb')
        in_ligand_path = os.path.join(data_dir, pdb_code, f'{pdb_code}_ligand.sdf')
        in_ligand_smi = smiles[f'{pdb_code}_ligand']
        affinity = affinities[pdb_code]

        if pdb_code in processed_pdb_codes or not os.path.exists(in_pdb_path) or not os.path.exists(in_ligand_path):
            continue

        try:
            valid_chains, csid = clean_and_split_protein(in_pdb_path=in_pdb_path, pdb_code=pdb_code)
        except Exception as e:
            print(f'{pdb_code}: unexpected error when splitting the file: {e}')
            continue

        ligand_to_save, chains_to_save, interactions = compute_interactions(
            chains=valid_chains,
            in_ligand_path=in_ligand_path,
            in_ligand_smi=in_ligand_smi,
            affinity=affinity,
        )

        for interaction in interactions:
            all_interactions.append({'pdb': pdb_code, **interaction})

        all_interactions_table = pd.DataFrame(all_interactions)
        if enable_resume and os.path.exists(out_interactions_table):
            all_interactions_table = pd.concat([interactions_table, all_interactions_table])
        all_interactions_table.to_csv(out_interactions_table, index=False)

        out_ligands_path = os.path.join(out_ligands_dir, f'{pdb_code}.sdf')
        with AllChem.SDWriter(out_ligands_path) as writer:
            writer.write(ligand_to_save)

        for chid in chains_to_save:
            out_chain_path = os.path.join(out_chains_dir, f'{pdb_code}_{chid}.pdb')
            prody.writePDB(out_chain_path, valid_chains[chid], csets=csid)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdbbind_dir', action='store', type=str, required=True)
    parser.add_argument('--out_chains_dir', action='store', type=str, required=True)
    parser.add_argument('--out_ligands_dir', action='store', type=str, required=True)
    parser.add_argument('--out_interactions_table', action='store', type=str, required=True)
    parser.add_argument('--enable_resume', action='store_true', default=False)
    args = parser.parse_args()

    # Disable ProDy and RDKit logs
    prody.confProDy(verbosity='none')
    RDLogger.logger().setLevel(RDLogger.ERROR)
    rdBase.DisableLog('rdApp.error')

    process(
        pdbbind_dir=args.pdbbind_dir,
        out_chains_dir=args.out_chains_dir,
        out_ligands_dir=args.out_ligands_dir,
        out_interactions_table=args.out_interactions_table,
        enable_resume=args.enable_resume,
    )
