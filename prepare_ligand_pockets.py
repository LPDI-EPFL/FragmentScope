import argparse
import pandas as pd
import os
import torch
import numpy as np

from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdmolops import FragmentOnBRICSBonds, GetMolFrags, GetSSSR
from src.processing import get_fragment_with_conformations, get_ligand_pocket_data
from tqdm import tqdm

from pdb import set_trace

p = argparse.ArgumentParser()
p.add_argument('--table', action='store', type=str,  required=True)
p.add_argument('--ligands', action='store', type=str,  required=True)
p.add_argument('--surfaces', action='store', type=str,  required=True)
p.add_argument('--pockets', action='store', type=str,  required=True)
p.add_argument('--radius', action='store', type=float,  required=False, default=3)


def get_joint_chain_surface_representation(surfaces_dir, pdb):
    joint_surface = {
        'coord': [],
        'normals': [],
        'embeddings': [],
    }
    chain_mask = []

    found_items = 0
    for fname in os.listdir(surfaces_dir):
        if fname.startswith(pdb) and fname.endswith('.pt'):
            chain = fname.split('_')[1].replace('.pt', '')
            data = torch.load(f'{surfaces_dir}/{fname}')
            found_items += 1
            for k, v in data.items():
                joint_surface[k].append(v.detach().cpu().numpy())

            chain_mask.append(np.array([chain] * len(data['coord'])))

    if found_items == 0:
        return None

    joint_surface['mask'] = chain_mask
    for k in joint_surface.keys():
        joint_surface[k] = np.concatenate(joint_surface[k], axis=0)

    return joint_surface


def main(table_path, ligands_dir, surfaces_dir, pockets_dir, radius):

    # Extracting fragments from ligands using BRICS
    valid_ligands_table = pd.read_csv(table_path)

    # Computing patches
    os.makedirs(pockets_dir, exist_ok=True)

    pockets = []
    ligands = []
    pockets_data = []

    uuid = 0
    for pdb, idx, ligand_smi in tqdm(valid_ligands_table[['pdb', 'idx', 'smi']].values):
        ligand = Chem.MolFromMolFile(f'{ligands_dir}/{pdb}_{idx}.mol')
        if ligand is None:
            continue

        surface = get_joint_chain_surface_representation(surfaces_dir, pdb)
        if surface is None:
            print(f'Could not find surface data for PDB={pdb}')
            continue

        coords = ligand.GetConformer().GetPositions()
        pocket_coords, pocket_normals, pocket_embeddings, pocket_mask = get_ligand_pocket_data(
            ligand_coords=coords,
            surface_coords=surface['coord'],
            surface_normals=surface['normals'],
            surface_embeddings=surface['embeddings'],
            surface_mask=surface['mask'],
            radius=radius,
        )

        for chain in set(pocket_mask):
            pockets.append({
                'coord': torch.tensor(pocket_coords[pocket_mask == chain]),
                'normals': torch.tensor(pocket_normals[pocket_mask == chain]),
                'embeddings': torch.tensor(pocket_embeddings[pocket_mask == chain]),
            })
            ligands.append(ligand)
            pockets_data.append({
                'uuid': uuid,
                'pdb': pdb,
                'idx': idx,
                'chain': chain,
                'ligand_smi': ligand_smi,
                'patch_size': np.sum(pocket_mask == chain),
            })
            uuid += 1

    pd.DataFrame(pockets_data).to_csv(f'{pockets_dir}/index.csv', index=False)
    torch.save(pockets, f'{pockets_dir}/pockets.pt')
    with Chem.SDWriter(f'{pockets_dir}/ligands.sdf') as w:
        for ligand in ligands:
            w.write(ligand)


if __name__ == '__main__':
    args = p.parse_args()
    main(
        table_path=args.table,
        ligands_dir=args.ligands,
        surfaces_dir=args.surfaces,
        pockets_dir=args.pockets,
        radius=args.radius
    )
