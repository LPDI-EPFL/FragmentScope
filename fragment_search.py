import argparse
import uuid as uuid_package
import subprocess
import pandas as pd
import os
import torch
import numpy as np
import random
import re

from general_utils import cd
from pathlib import Path
from ple.protein_ligand_encoder import dMasifSearch
from rdkit import Chem
from src.alignment import align_ransac, transform_homogeneous, transform_vectors, transform_molecule, transform_homogeneous_molecule
from src.processing import get_ligand_pocket_data
from torch_scatter import scatter
import prody

from pdb import set_trace

parser = argparse.ArgumentParser()
parser.add_argument('--input_protein', action='store', type=str,  required=True)
parser.add_argument('--reference_fragment', action='store', type=str,  required=True)
parser.add_argument('--n_candidates', action='store', type=int, required=False, default=10)
parser.add_argument('--output_dir', action='store', type=str,  required=True)
parser.add_argument('--query_name', action='store', type=str,  required=False, default=None)

parser.add_argument('--checkpoint', action='store', type=str, required=True)
parser.add_argument('--reduce', action='store', type=str, required=True)
parser.add_argument('--patches_dir', action='store', type=str,  required=True)
parser.add_argument('--patch_radius', action='store', type=float,  required=False, default=3)

# Initial library filtering parameters
parser.add_argument('--min_patch_size', action='store', type=int,  required=False, default=10)
parser.add_argument('--remove_phosphates', action='store_true', type=bool,  required=False, default=False)
parser.add_argument('--interactions', action='store', type=str,  required=False, default='ignore')
parser.add_argument('--valid_only', action='store_true', type=bool,  required=False, default=False)

# RANSAC parameters
parser.add_argument('--distance_threshold', action='store', type=float, required=True)
parser.add_argument('--ransac_n', action='store', type=int, required=True)
parser.add_argument('--max_iter', action='store', type=int, required=True)
parser.add_argument('--max_validation', action='store', type=int, required=True)
parser.add_argument('--icp', action='store', type=str, required=True)

parser.add_argument('--device', action='store', type=str, required=True)
parser.add_argument('--seed', action='store', type=int,  required=False, default=42)


INTERACTIONS = [
    'hydrophoibic',
    'hbond_donor',
    'hbond_acceptor',
    'pistack',
    'halogen_bond_donor',
    'saltbridge_lneg',
    'saltbridge_pneg',
]


def clean_and_load_protein(qid, protein_path, reduce, output_dir):
    temp_path_0 = f'{output_dir}/{qid}_single_model.pdb'
    temp_path_1 = f'{output_dir}/{qid}_no_hydrogens.pdb'
    clean_protein_path = f'{output_dir}/{qid}_clean_protein.pdb'

    subprocess.run(f'pdb_selmodel -1 {protein_path} > {temp_path_0}', shell=True)
    subprocess.run(f'pdb_delelem -H {temp_path_0} > {temp_path_1}', shell=True)
    subprocess.run(f'pdb_delhetatm {temp_path_1} > {clean_protein_path}', shell=True)
    # TODO: remove TER lines
    with cd(output_dir):
        subprocess.run(f'pdb_splitchain {clean_protein_path}', shell=True)

    protein_data_list = []
    for fname in os.listdir(output_dir):
        if fname == f'{qid}_clean_protein.pdb':
            continue
        if fname.startswith(f'{qid}_clean_protein') and fname.endswith('.pdb'):
            name = fname.replace('.pdb', '')
            chain = name.split('_')[3]
            input_path = f'{output_dir}/{name}.pdb'
            output_path = f'{output_dir}/{name}_protonated.pdb'
            subprocess.run(f'{reduce} {input_path} > {output_path} 2> /dev/null', shell=True)
            protein_data_list.append({
                'path': output_path,
                'chain': chain,
            })

    return protein_data_list


def compute_surfaces(protein_data_list, model):
    surfaces = []
    for protein_data in protein_data_list:
        surface = compute_surface(protein_data['path'], model=model)
        surfaces.append({**surface, 'chain': protein_data['chain']})
    return surfaces


def compute_surface(protein_path, model):
    protein = model.encode_protein(Path(protein_path), faces=True)
    return {
        'coord': protein['xyz'].detach(),
        'normals': protein['normals'].detach(),
        'embeddings': protein['desc'].detach(),
    }


def get_joint_chain_surface_representation(surfaces):
    joint_surface = {
        'coord': [],
        'normals': [],
        'embeddings': [],
    }
    chain_mask = []
    for i, surface in enumerate(surfaces):
        chain_mask.append(torch.ones(len(surface['coord'])) * i)
        for k, v in surface.items():
            if k != 'chain':
                joint_surface[k].append(v)

    joint_surface['mask'] = chain_mask
    for k in joint_surface.keys():
        if k != 'chain':
            joint_surface[k] = torch.cat(joint_surface[k], dim=0).detach().cpu().numpy()

    return joint_surface


def get_surface_patches(fragment_mol, surfaces, radius, device):
    coords = fragment_mol.GetConformer().GetPositions()
    surface = get_joint_chain_surface_representation(surfaces)
    pocket_coords, pocket_normals, pocket_embeddings, pocket_mask = get_ligand_pocket_data(
        ligand_coords=coords,
        surface_coords=surface['coord'],
        surface_normals=surface['normals'],
        surface_embeddings=surface['embeddings'],
        surface_mask=surface['mask'],
        radius=radius,
    )
    patches = []
    for chain in set(pocket_mask):
        patches.append({
            'coord': torch.tensor(pocket_coords[pocket_mask == chain], device=device),
            'normals': torch.tensor(pocket_normals[pocket_mask == chain], device=device),
            'embeddings': torch.tensor(pocket_embeddings[pocket_mask == chain], device=device),
        })

    return patches

def check_clashes( atoms, mol):
    mark = True
    for i, atom in enumerate(mol.GetAtoms()):
        positions_1 = mol.GetConformer().GetAtomPosition(i)
                # print([positions_1.x,positions_1.y,positions_1.z])

        for j, atom_2 in enumerate(atoms.GetAtoms()):
            positions_2 = atoms.GetConformer().GetAtomPosition(j)
                    # print([positions_2.x,positions_2.y,positions_2.z])
            x = positions_2 - positions_1

            dist_3d = np.sqrt(x.x ** 2 + x.y ** 2 + x.z ** 2)
            if dist_3d <= 2.0:  # abs(x.x)>=1 and abs(x.y)>=1 and abs(x.z)>=1:

                mark = False

    return mark



class Library:
    def __init__(
            self, patches_dir, min_patch_size, remove_phosphates, interactions, valid_only,
            distance_threshold, ransac_n, max_iter, max_validation, icp, device,
    ):
        # ################## #
        # Filtering parameters
        # ################## #
        self.min_patch_size = min_patch_size
        self.remove_phosphates = remove_phosphates
        self.interactions = interactions
        self.valid_only = valid_only
        assert self.interactions in {'ignore', 'all', 'all_except_hydrophobic'}

        # ################## #
        # Alignment parameters
        # ################## #
        self.distance_threshold = distance_threshold
        self.ransac_n = ransac_n
        self.max_iter = max_iter
        self.max_validation = max_validation
        self.icp = icp
        self.device = device

        # ############# #
        # Loading patches
        # ############# #
        self.index = pd.read_csv(f'{patches_dir}/index.csv')

        # Filtering out outliers
        # To do: adjust to different radii
        # index = index[(index.patch_size >= 100) & (index.patch_size <= 300)]
        
        self.index = self.index[self.index.patch_size > 10]# & ~self.frag_smi.str.contain('CCCCCCCCC')]
        self.index=self.index[self.index["frag_smi"].apply(lambda x: 'CCCCCCCCC' not in x)]
       # self.index = self.index[~self.index['frag_smi'].str.extract(r'(CCCCCCCCC)')]

        valid_uuids = set(self.index.uuid.values)
        self.new2old_uuds = {i: u for i, u in enumerate(valid_uuids)}
        self.index.uuid = np.arange(len(valid_uuids))

        self.fragments = [
            frag
            for i, frag in enumerate(Chem.SDMolSupplier(f'{patches_dir}/fragments.sdf', sanitize=False))
            if i in valid_uuids
        ]
        self.patches = [
            patch
            for i, patch in enumerate(torch.load(f'{patches_dir}/patches.pt', map_location=device))
            if i in valid_uuids
        ]
        # self.global_embeddings = torch.stack([patch['embeddings'].mean(0) for patch in self.patches], dim=0)
        # assert len(self.index) == len(self.fragments) == len(self.patches) == len(self.global_embeddings)

        self.all_patches = []
        self.all_mask = []

        # for j in range(0, len(self.patches), 5900):
        #     mask_patch = []
        #     emb = torch.cat([patch['embeddings'] for patch in self.patches[j:j + 5900]], dim=0)
        #     self.all_patches.append(emb)
        #     start = 0
        #
        #     for m in range(j, j + 5900):
        #         try:
        #             mask_patch.extend(torch.ones(len(self.patches[m]['coord'])) * start)
        #         except:
        #             pass
        #         start += 1
        #     self.all_mask.append(mask_patch)

        batch_size = 5900
        for j in range(0, len(self.patches), batch_size):
            mask = []
            for k in range(batch_size):
                if j + k >= len(self.patches):
                    break
                mask += [k] * len(self.patches[j + k]['coord'])
            mask = torch.tensor(mask, dtype=torch.long, device=self.device)
            patches = torch.cat([patch['embeddings'] for patch in self.patches[j:j + batch_size]], dim=0)

            self.all_mask.append(mask)
            self.all_patches.append(patches)

    def load_index(self, index_path):
        self.index = pd.read_csv(index_path)

        # Filter by patch size
        self.index = self.index[self.index.patch_size > self.min_patch_size]

        # Filter by phosphates
        if self.remove_phosphates:
            self.index['sorted_atoms'] = self.index.frag_smi.apply(
                lambda smi: ''.join(sorted(set(re.sub('[^a-zA-Z0-9]', '', smi))))
            )  # sorted list of unique atomic symbols found in a fragment
            self.index = self.index[~self.index.sorted_atoms.isin(['OP', 'HOP', 'COP', 'NOP'])]

        # Filter by interactions
        if self.interactions != 'ignore':
            self.index['interaction_flag'] = False
            for i in INTERACTIONS:
                if i == 'hydrophoibic' and self.interactions == 'all_except_hydrophobic':
                    continue
                self.index['interaction_flag'] |= self.index[i]

            self.index = self.index[self.index['interaction_flag']]

        # Filter by validity (custom ligand filters)
        if self.valid_only:
            self.index = self.index[self.index.is_valid]

        valid_uuids = set(self.index.uuid.values)
        self.uuid_mapping = {i: u for i, u in enumerate(valid_uuids)}
        self.index.uuid = np.arange(len(valid_uuids))
        return valid_uuids

    def global_search(self, patch, top_k=200):
        # global_embedding = patch['embeddings'].mean(0)
        # distances = torch.cdist(global_embedding[None, :], self.global_embeddings)[0]
        # self.index['distance'] = distances.detach().cpu().numpy()

        global_embedding = patch['embeddings']
        all_means = []
        for patches, mask in zip(self.all_patches, self.all_mask):
            distances = torch.cdist(global_embedding, patches)
            min_dists = distances.min(0).values
            patches_mean = scatter(min_dists, mask, dim=0, reduce='mean')
            all_means.extend(patches_mean.detach().cpu().numpy())

        self.index['distance'] = all_means
        top = (
            self.index
            .groupby('frag_smi')
            .apply(lambda df: df.sort_values(by='distance').head(3))
            .reset_index(drop=True)
        )
        top = top.sort_values(by='distance').head(top_k)
        return top

    def align(self, query_pocket, candidate_uuids):
        pairs = []
        for i in candidate_uuids:
            found_pocket = self.patches[i]

            coords1 = query_pocket['coord'].cpu().detach().numpy()
            normals1 = query_pocket['normals'].cpu().detach().numpy()
            embeddings1 = query_pocket['embeddings'].cpu().detach().numpy()

            coords2 = found_pocket['coord'].cpu().detach().numpy()
            normals2 = found_pocket['normals'].cpu().detach().numpy()
            embeddings2 = found_pocket['embeddings'].cpu().detach().numpy()

            # Centering
            center1 = coords1.mean(0)
            center2 = coords2.mean(0)
            centered_coords1 = coords1 - center1
            centered_coords2 = coords2 - center2

            H, loss = align_ransac(
                ri=centered_coords1,
                ni=normals1,
                fi=embeddings1,
                rj=centered_coords2,
                nj=normals2,
                fj=embeddings2,
                distance_threshold=self.distance_threshold,
                ransac_n=self.ransac_n,
                max_iter=self.max_iter,
                max_validation=self.max_validation,
                icp=self.icp,
            )

            aligned_coords2 = transform_homogeneous(H, centered_coords2)
            aligned_normals2 = transform_vectors(np.zeros(3), H[:3, :3], normals2)

            # Pair
            pair = {
                'uuid': i,
                'coords_1': torch.tensor(centered_coords1, device=self.device, dtype=torch.float32),
                'coords_2': torch.tensor(aligned_coords2, device=self.device, dtype=torch.float32),
                'normals_1': torch.tensor(normals1, device=self.device, dtype=torch.float32),
                'normals_2': torch.tensor(aligned_normals2, device=self.device, dtype=torch.float32),
                'embeddings_1': torch.tensor(embeddings1, device=self.device, dtype=torch.float32),
                'embeddings_2': torch.tensor(embeddings2, device=self.device, dtype=torch.float32),
                'query_center': center1,
                'found_center': center2,
                'H': H,
                'coords_found':torch.tensor(coords2, device=self.device, dtype=torch.float32),
                'normals_found':torch.tensor(normals2, device=self.device, dtype=torch.float32)
            }
            pairs.append(pair)

        return pairs

    def score(self, pairs):
        results = []

        for pair in pairs:
            c1, e1 = pair['coords_1'], pair['embeddings_1']
            c2, e2 = pair['coords_2'], pair['embeddings_2']
            if len(c1) < len(c2):
                indices = torch.cdist(c1, c2).argmin(-1)
                e2 = e2[indices]
            else:
                indices = torch.cdist(c2, c1).argmin(-1)
                e1 = e1[indices]

            s = torch.linalg.norm(e1 - e2, dim=1).mean().item()
            s = 1 / np.exp(s)
            results.append({
                'uuid': pair['uuid'],
                'score': s,
                'query_center': pair['query_center'],
                'found_center': pair['found_center'],
                'patch_coords': pair['coords_2'],
                'H': pair['H'],

                'normals':pair['normals_2'],#
                'embeddings':pair['embeddings_2'],#,
                'coords_found':pair['coords_found'],
                'normals_found': pair['normals_found']
            })

        return results


    def return_fragments(self, scoring_results, n_candidates, atoms):
        found_fragments = []
        found_patches = {'coords':[],'normals':[]}


        for res in sorted(scoring_results, key=lambda d: d['score'], reverse=True):
            uuid = res['uuid']
            score = res['score']
            t1, R1 = -res['found_center'], np.eye(3)
            t2, R2 = res['query_center'], np.eye(3)

            transformed_fragment_mol = transform_molecule(t1, R1, self.fragments[uuid])
            transformed_fragment_mol = transform_homogeneous_molecule(res['H'], transformed_fragment_mol)
            transformed_fragment_mol = transform_molecule(t2, R2, transformed_fragment_mol)
            transformed_fragment_mol.SetProp('_Name', f'{self.new2old_uuds[res["uuid"]]}_{score:.3f}')
           # if check_clashes(transformed_fragment_mol,atoms) ==True:
           #     found_fragments.append(transformed_fragment_mol)
           #      patch_coords = res['patch_coords']
           #      patch_coords = transform_vectors(t2, R2, patch_coords.cpu().detach().numpy())
           #      found_patches['coords'].append(patch_coords)
           #      found_patches['normals'].append(res['normals'])
       # d1 = {key: value[:n_candidates] for key, value in found_patches.items()}
            transformed_fragment_mol.SetProp('_Name', f'{self.uuid_mapping[res["uuid"]]}_{score:.3f}')
            found_fragments.append(transformed_fragment_mol)



        return found_fragments[:n_candidates],d1 #found_patches[:n_candidates]


def main(protein_path, fragment_path, checkpoint, reduce, patches_dir, patch_radius, output_dir, device, args):

    if not protein_path.endswith('.pdb'):
        print(f'ERROR: input protein file should be in PDB format and with `.pdb` extension')
        return

    if not fragment_path.endswith('.sdf'):
        print(f'ERROR: reference fragment file should be in SDF format and with `.sdf` extension')
        return

    if args.query_name is None:
        qid = uuid_package.uuid4().hex
        print('Generated Query ID:', qid)
    else:
        qid = args.query_name

    if os.path.exists(output_dir):
        for fname in os.listdir(output_dir):
            if fname.startswith(qid):
                print(f'ERROR: Output directory should not contain files with names starting with `{qid}`')
                return

    # Reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Loading dMaSIF model
    model = dMasifSearch.load_from_checkpoint(checkpoint, map_location=device)
    model.to(args.device)
    model.eval()
    print(f'Loaded dMaSIF model {args.checkpoint}')

    fragment = Chem.SDMolSupplier(fragment_path, sanitize=False)[0]

    fragment_pdb = Chem.PDBWriter(f'{output_dir}/reference_fragment.pdb')
    fragment_pdb.write(fragment)
    fragment_pdb.close()

    ligand_pdb = prody.parsePDB(f'{output_dir}/reference_fragment.pdb')
    protein_pdb = prody.parsePDB(protein_path)

    atoms = protein_pdb.select('within 5 of center', center=ligand_pdb)
    out_atoms_around = prody.writePDB(f'{output_dir}/atoms_around_reference_fragment.pdb', atoms)
    atoms_  = Chem.MolFromPDBFile(f'{output_dir}/atoms_around_reference_fragment.pdb', sanitize=False)




    with Chem.SDWriter(f'{output_dir}/{qid}_reference_fragment.sdf') as w:
        w.write(fragment)
    print(f'Loaded reference fragment from {fragment_path}')

    protein_data_list = clean_and_load_protein(qid, protein_path, reduce, output_dir)
    surfaces = compute_surfaces(protein_data_list, model=model)
    for surface in surfaces:
        chain = surface['chain']
        np.save(f'{output_dir}/{qid}_surface_{chain}.npy', surface['coord'].cpu().detach().numpy())
    print(f'Loaded protein from {protein_path}')
    print(f'Detected {len(surfaces)} chains. Each chain will be processed separately')

    query_patches = get_surface_patches(fragment, surfaces, patch_radius, device=device)
    for i, patch in enumerate(query_patches):
        np.save(f'{output_dir}/{qid}_query_patch_{i}.npy', patch['coord'].cpu().detach().numpy())
    print(f'Determined {len(query_patches)} query patches based on the reference fragment')

    library = Library(
        patches_dir,
        min_patch_size=args.min_patch_size,
        remove_phosphates=args.remove_phosphates,
        interactions=args.interactions,
        valid_only=args.valid_only,
        distance_threshold=args.distance_threshold,
        ransac_n=args.ransac_n,
        max_iter=args.max_iter,
        max_validation=args.max_validation,
        icp=args.icp,
        device=args.device
    )
    print(f'Set up the library from {patches_dir}')
    print()

    for i, patch in enumerate(query_patches):
        print(f'Starting search for patch {i}')

        candidates = library.global_search(patch, top_k=400)
        print(f'1. Global search completed: selected {len(candidates)} candidates')

        pairs = library.align(patch, candidates.uuid.values)
        output_patch_path_temp = f'{output_dir}/{qid}_candidates_{i}'
       # for k in range(200):
       #     d_one_ = {'xyz': pairs[k]['coords_found'], 'normals': pairs[k]['normals_found']}
       #     np.save(f'{output_patch_path_temp}_{k}_found.npy', d_one_)  # )patches[j])

        print(f'2. Alignment completed')

        results = library.score(pairs)
        print(f'3. Scoring completed')

        for k in range(200):
            d_one_ = {'xyz': results[k]['coords_found'], 'normals': results[k]['normals_found']}
            np.save(f'{output_patch_path_temp}_{k}_found.npy', d_one_)  # )patches[j])




        fragments, patches = library.return_fragments(results, args.n_candidates, atoms_)
        output_candidates_path = f'{output_dir}/{qid}_candidates_{i}.sdf'
        output_patch_path_temp = f'{output_dir}/{qid}_candidates_{i}'
        with Chem.SDWriter(output_candidates_path) as w:
            for j, fragment in enumerate(fragments):
                d_one = {'xyz':patches['coords'][j], 'normals':patches['normals'][j]}
                w.write(fragment)
                np.save(f'{output_patch_path_temp}_{j}.npy', d_one)#)patches[j])
        print(f'4. Top-{len(fragments)} are saved in {output_candidates_path}')
        print()


if __name__ == '__main__':
    arguments = parser.parse_args()
    main(
        protein_path=arguments.input_protein,
        fragment_path=arguments.reference_fragment,
        checkpoint=arguments.checkpoint,
        reduce=arguments.reduce,
        patches_dir=arguments.patches_dir,
        patch_radius=arguments.patch_radius,
        output_dir=arguments.output_dir,
        device=arguments.device,
        args=arguments,
    )
