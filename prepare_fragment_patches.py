import argparse
import pandas as pd
import os
import torch
import numpy as np

from general_utils import disable_rdkit_logging
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdmolops import FragmentOnBRICSBonds, GetMolFrags
from src.processing import get_ligand_pocket_data
from tqdm import tqdm

from pdb import set_trace

p = argparse.ArgumentParser()
p.add_argument('--ligands', action='store', type=str,  required=True)
p.add_argument('--surfaces', action='store', type=str,  required=True)
p.add_argument('--interactions_filtered', action='store', type=str,  required=True)
p.add_argument('--patches', action='store', type=str,  required=True)
p.add_argument('--radius', action='store', type=float,  required=False, default=3)
p.add_argument('--job_id', action='store', type=int,  required=False, default=None)
p.add_argument('--n_jobs', action='store', type=int,  required=False, default=None)
p.add_argument('--limit', action='store', type=int,  required=False, default=None)
p.add_argument('--interaction_profiles', action='store', type=str,  required=False, default=None)


INTERACTIONS = [
    'hydrophobic',
    'hbond_donor',
    'hbond_acceptor',
    'pistack',
    'halogen_bond_donor',
    'saltbridge_lneg',
    'saltbridge_pneg',
]


def clean_fragment(mol):
    emol = Chem.EditableMol(mol)
    for i in range(mol.GetNumAtoms())[::-1]:
        if mol.GetAtomWithIdx(i).GetAtomicNum() == 0:
            emol.RemoveAtom(i)
    return emol.GetMol()


def clean_arom_fragment(mol):
    # replace dummy atom with hydrogen instead of deleting it
    emol = Chem.EditableMol(mol)
    for i in range(mol.GetNumAtoms())[::-1]:
        if mol.GetAtomWithIdx(i).GetAtomicNum() == 0:
            emol.ReplaceAtom(i, Chem.Atom(1))
    return Chem.RemoveHs(emol.GetMol())


def get_BRICS_fragments(mol, pdb, profiles=None):
    ligand_name = mol.GetProp("_Name")
    atom2interactions = {}
    if profiles is not None:
        profiles = profiles.get(pdb, dict()).get(ligand_name, dict())
        for chain, interactions in profiles.items():
            for interaction_name in INTERACTIONS:
                for atom in interactions.get(interaction_name, []):
                    atom2interactions.setdefault(atom, dict())
                    atom2interactions[atom].setdefault(interaction_name, set()).add(chain)

    error = False
    for atom, interactions in atom2interactions.items():
        for interaction_name, chains in interactions.items():
            try:
                mol.GetAtomWithIdx(atom - 1).SetProp(interaction_name, ','.join(chains))
            except:
                error = True
                break
        if error:
            print(f'Problem with profile of {ligand_name}, PDB={pdb}')
            break

    fragments = []

    for frag in GetMolFrags(FragmentOnBRICSBonds(mol), asMols=True):
        frag_clean = clean_fragment(frag)
        try:
            Chem.SanitizeMol(frag_clean)
        except:
            continue
        if 150 < ExactMolWt(frag_clean) <= 500 and frag_clean.GetNumAtoms() > 4:
        #if 60 < ExactMolWt(frag) <= 300 and frag.GetNumAtoms() > 2:
            fragments.append(frag_clean)

    return fragments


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


def main(
        ligands_dir, surfaces_dir, interactions_filtered, output_dir,
        radius, limit, interaction_profiles, job_id, n_jobs
):

    if job_id is not None and n_jobs is not None:
        print(f'Going to prepare fragments with {n_jobs} jobs. Current job ID is {job_id}')
        print(f'Results will be saved to {output_dir}')

        index_dir = f'{output_dir}/index'
        patches_dir = f'{output_dir}/patches'
        fragments_dir = f'{output_dir}/fragments'

        index_path = f'{index_dir}/{job_id}.csv'
        patches_path = f'{patches_dir}/{job_id}.pt'
        fragments_path = f'{fragments_dir}/{job_id}.sdf'

        os.makedirs(index_dir, exist_ok=True)
        os.makedirs(patches_dir, exist_ok=True)
        os.makedirs(fragments_dir, exist_ok=True)
    else:
        print(f'Going to prepare fragments with single job')
        print(f'Results will be saved to {output_dir}')
        index_path = f'{output_dir}/index.csv'
        patches_path = f'{output_dir}/patches.pt'
        fragments_path = f'{output_dir}/fragments.sdf'

    interactions_filtered_table = pd.read_csv(interactions_filtered)
    interactions_filtered_table = interactions_filtered_table[interactions_filtered_table.is_valid]
    valid_identifiers = (
        interactions_filtered_table.pdb + '_' +
        interactions_filtered_table.chain + '_' +
        interactions_filtered_table.ligand
    ).unique()
    valid_identifiers = set(valid_identifiers)

    patches = []
    fragments = []
    patches_data = []

    uuid = 0

    profiles = dict()
    if interaction_profiles is not None:
        plip_table = pd.read_csv(interaction_profiles)
        for i, row in plip_table.iterrows():
            profiles.setdefault(row['pdb'], dict())
            profiles[row['pdb']][row['ligand']] = dict()
            profiles[row['pdb']][row['ligand']][row['chain']] = dict()
            for interaction_name in INTERACTIONS:
                atoms = row[interaction_name]
                if pd.isna(atoms):
                    continue
                atoms = set((map(int, map(float, atoms.split(',')))))
                profiles[row['pdb']][row['ligand']][row['chain']][interaction_name] = atoms

    for fnum, fname in enumerate(tqdm(os.listdir(ligands_dir)[:limit])):
        if n_jobs is not None and job_id is not None and fnum % n_jobs != job_id:
            continue

        if not fname.endswith('.sdf'):
            continue

        pdb = fname.split('.')[0]
        if not len(pdb) == 4:
            continue

        surface = get_joint_chain_surface_representation(surfaces_dir, pdb)
        if surface is None:
            continue

        supp = Chem.SDMolSupplier(os.path.join(ligands_dir, fname))
        for idx, ligand in enumerate(supp):
            for frag in get_BRICS_fragments(ligand, pdb, profiles):
                if frag is None:
                    continue

                coords = frag.GetConformer().GetPositions()
                pocket_coords, pocket_normals, pocket_embeddings, pocket_mask = get_ligand_pocket_data(
                    ligand_coords=coords,
                    surface_coords=surface['coord'],
                    surface_normals=surface['normals'],
                    surface_embeddings=surface['embeddings'],
                    surface_mask=surface['mask'],
                    radius=radius,
                )
                for chain in set(pocket_mask):
                    patches.append({
                        'coord': torch.tensor(pocket_coords[pocket_mask == chain]),
                        'normals': torch.tensor(pocket_normals[pocket_mask == chain]),
                        'embeddings': torch.tensor(pocket_embeddings[pocket_mask == chain]),
                    })
                    fragments.append(frag)
                    ligand_name = ligand.GetProp('_Name')
                    patch_data = {
                        'uuid': uuid,
                        'pdb': pdb,
                        'idx': idx,
                        'chain': chain,
                        'ligand': ligand_name,
                        'frag_smi': Chem.MolToSmiles(frag),
                        'patch_size': np.sum(pocket_mask == chain),
                        'is_valid': (f'{pdb}_{chain}_{ligand_name}' in valid_identifiers)
                    }
                    interactions_data = {interaction_name: False for interaction_name in INTERACTIONS}
                    for atom in frag.GetAtoms():
                        props = atom.GetPropsAsDict()
                        for interaction_name in INTERACTIONS:
                            if chain in set(str(props.get(interaction_name, '')).split(',')):
                                interactions_data[interaction_name] = True

                    patch_data.update(interactions_data)
                    patches_data.append(patch_data)
                    uuid += 1

        if fnum % 5000 == 0:
            pd.DataFrame(patches_data).to_csv(index_path, index=False)
            torch.save(patches, patches_path)
            with Chem.SDWriter(fragments_path) as w:
                for frag in fragments:
                    w.write(frag)

    pd.DataFrame(patches_data).to_csv(index_path, index=False)
    torch.save(patches, patches_path)
    with Chem.SDWriter(fragments_path) as w:
        for frag in fragments:
            w.write(frag)


if __name__ == '__main__':
    disable_rdkit_logging()
    args = p.parse_args()
    main(
        ligands_dir=args.ligands,
        surfaces_dir=args.surfaces,
        interactions_filtered=args.interactions_filtered,
        output_dir=args.patches,
        radius=args.radius,
        limit=args.limit,
        interaction_profiles=args.interaction_profiles,
        job_id=args.job_id,
        n_jobs=args.n_jobs,
    )
