import sys
import uuid as uuid_package

sys.path.append('dmasif_nlp')

import subprocess
import pandas as pd
import os
import torch
import numpy as np
import torch.nn.functional as F
import random

from dmasif_nlp.Arguments import parser
from dmasif_nlp.geometry_processing import atoms_to_points_normals
from rdkit import Chem
from src.alignment import align_ransac, transform_homogeneous, transform_vectors, transform_molecule, transform_homogeneous_molecule
from src.models import dMaSIF
from src.processing import create_protein_structure_data, get_ligand_pocket_data
from src.scoring.dataset import PairsDataset
from src.scoring.model import ScoringModelSimple, ScoringModel
from utils import cd

from pdb import set_trace

parser.add_argument('--input_protein', action='store', type=str,  required=True)
parser.add_argument('--reference_ligand', action='store', type=str,  required=True)
parser.add_argument('--n_candidates', action='store', type=int, required=False, default=10)
parser.add_argument('--output_dir', action='store', type=str,  required=True)
parser.add_argument('--query_name', action='store', type=str,  required=False, default=None)

parser.add_argument('--checkpoint', action='store', type=str, required=True)
parser.add_argument('--reduce', action='store', type=str, required=True)
parser.add_argument('--pockets_dir', action='store', type=str,  required=True)
parser.add_argument('--pocket_radius', action='store', type=float,  required=False, default=3)

parser.add_argument('--distance_threshold', action='store', type=float, required=True)
parser.add_argument('--ransac_n', action='store', type=int, required=True)
parser.add_argument('--max_iter', action='store', type=int, required=True)
parser.add_argument('--max_validation', action='store', type=int, required=True)
parser.add_argument('--icp', action='store', type=str, required=True)

parser.add_argument('--scoring_checkpoint', action='store', type=str, required=True)
args = parser.parse_args()


def clean_and_load_protein(qid, protein_path, reduce, output_dir, device):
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
            protein_data = create_protein_structure_data(output_path, fname, device, chain=chain)
            protein_data_list.append(protein_data)

    return protein_data_list


def compute_surfaces(protein_data_list, model, distance, resolution, sup_sampling, variance):
    surfaces = []
    for protein_data in protein_data_list:
        surface = compute_surface(
            protein_data,
            model=model,
            distance=distance,
            resolution=resolution,
            sup_sampling=sup_sampling,
            variance=variance,
        )
        surfaces.append({**surface, 'chain': protein_data.chain_id})
    return surfaces


def compute_surface(protein_data, model, distance, resolution, sup_sampling, variance):
    atom_batch = torch.zeros(protein_data.atom_coords.shape[0], dtype=torch.int8)
    protein_data.atom_batch = atom_batch.to(protein_data.atom_coords.device)
    point_coords, normals, point_batch = atoms_to_points_normals(
        atoms=protein_data.atom_coords,
        atomtypes=protein_data.atom_types,
        batch=protein_data.atom_batch,
        distance=distance,
        resolution=resolution,
        sup_sampling=sup_sampling,
        variance=variance,
    )
    protein_data.point_coords = point_coords
    protein_data.normals = normals
    protein_data.point_batch = point_batch
    embeddings = model(protein_data)

    return {
        'coord': protein_data.point_coords.detach(),
        'normals': protein_data.normals.detach(),
        'embeddings': embeddings.detach(),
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


def get_surface_pockets(ligand_mol, surfaces, radius, device):
    coords = ligand_mol.GetConformer().GetPositions()
    surface = get_joint_chain_surface_representation(surfaces)
    pocket_coords, pocket_normals, pocket_embeddings, pocket_mask = get_ligand_pocket_data(
        ligand_coords=coords,
        surface_coords=surface['coord'],
        surface_normals=surface['normals'],
        surface_embeddings=surface['embeddings'],
        surface_mask=surface['mask'],
        radius=radius,
    )
    pockets = []
    for chain in set(pocket_mask):
        pockets.append({
            'coord': torch.tensor(pocket_coords[pocket_mask == chain], device=device),
            'normals': torch.tensor(pocket_normals[pocket_mask == chain], device=device),
            'embeddings': torch.tensor(pocket_embeddings[pocket_mask == chain], device=device),
        })

    return pockets


class Library:
    def __init__(
            self, pockets_dir, distance_threshold, ransac_n, max_iter, max_validation, icp,
            scoring_checkpoint_path, device,
    ):
        # ################## #
        # Alignment parameters
        # ################## #
        self.distance_threshold = distance_threshold
        self.ransac_n = ransac_n
        self.max_iter = max_iter
        self.max_validation = max_validation
        self.icp = icp
        self.device = device

        # ##################### #
        # Loading scoring model #
        # ##################### #
        chkp = torch.load(scoring_checkpoint_path)
        hparams = chkp['hyper_parameters']
        state_dict = chkp['state_dict']
        model_name = hparams.get('scoring_model')
        if model_name is None:
            self.scoring_model = ScoringModel(
                root=hparams['root'],
                model_name=hparams['model_name'],
                fragments='ligand',
                radius=hparams['radius'],
                invert_dist=hparams['invert_dist'],
                skip_dist=hparams['skip_dist'],
                batch_size=hparams['batch_size'],
                optimizer=hparams['optimizer'],
                lr=hparams['lr'],
                l2_regularization=hparams['l2_regularization']
            )
            self.scoring_model.load_state_dict(state_dict)
        elif model_name == 'ScoringModelSimple':
            self.scoring_model = ScoringModelSimple(
                layers_num=hparams['layers_num'],
                hidden_dim=hparams['hidden_dim'],
                root=hparams['root'],
                model_name=hparams['model_name'],
                fragments='ligand',
                radius=hparams['radius'],
                invert_dist=hparams['invert_dist'],
                skip_dist=hparams['skip_dist'],
                batch_size=hparams['batch_size'],
                optimizer=hparams['optimizer'],
                lr=hparams['lr'],
                l2_regularization=hparams['l2_regularization']
            )
            self.scoring_model.load_state_dict(state_dict)

        self.scoring_model = self.scoring_model.eval().to(device=self.device)
        self.hparams = hparams

        # ############# #
        # Loading pockets
        # ############# #
        self.index = pd.read_csv(f'{pockets_dir}/index.csv')

        # Filtering out outliers
        # To do: adjust to different radii
        # index = index[(index.patch_size >= 100) & (index.patch_size <= 300)]
        valid_uuids = set(self.index.uuid.values)

        self.ligands = [
            ligand
            for i, ligand in enumerate(Chem.SDMolSupplier(f'{pockets_dir}/ligands.sdf', sanitize=False))
            if i in valid_uuids
        ]
        self.pockets = [
            pocket
            for i, pocket in enumerate(torch.load(f'{pockets_dir}/pockets.pt', map_location=device))
            if i in valid_uuids
        ]
        self.global_embeddings = torch.stack([pocket['embeddings'].mean(0) for pocket in self.pockets], dim=0)
        assert len(self.index) == len(self.ligands) == len(self.pockets) == len(self.global_embeddings)

    def global_search(self, pocket, top_k=100):
        global_embedding = pocket['embeddings'].mean(0)
        distances = torch.cdist(global_embedding[None, :], self.global_embeddings)[0]
        self.index['distance'] = distances.detach().cpu().numpy()
        top = (
            self.index
            .groupby('ligand_smi')
            .apply(lambda df: df.sort_values(by='distance').head(3))
            .reset_index(drop=True)
        )
        top = top.sort_values(by='distance').head(top_k)
        return top

    def align(self, query_pocket, candidate_uuids):
        pairs = []
        for i in candidate_uuids:
            found_pocket = self.pockets[i]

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
            }
            pairs.append(pair)

        return pairs

    def score(self, pairs):
        results = []
        for pair in pairs:
            features1, features2 = PairsDataset.create_features(
                pair=pair,
                invert_dist=self.hparams['invert_dist'],
                device=self.device,
            )
            scoring_input = {
                'features_p1': features1,
                'features_p2': features2,
                'batch_p1': torch.zeros(len(features1), device=self.device, dtype=torch.int64),
                'batch_p2': torch.zeros(len(features2), device=self.device, dtype=torch.int64),
            }
            output = self.scoring_model(scoring_input)
            nn_score = F.softmax(output).detach().cpu().numpy()[0, 1]
            results.append({
                'uuid': pair['uuid'],
                'score': nn_score,
                'query_center': pair['query_center'],
                'found_center': pair['found_center'],
                'H': pair['H'],
            })

        return results

    def return_ligands(self, scoring_results, n_candidates):
        found_ligands = []
        for res in sorted(scoring_results, key=lambda d: d['score'], reverse=True)[:n_candidates]:
            uuid = res['uuid']
            score = res['score']
            t1, R1 = -res['found_center'], np.eye(3)
            t2, R2 = res['query_center'], np.eye(3)

            transformed_ligand_mol = transform_molecule(t1, R1, self.ligands[uuid])
            transformed_ligand_mol = transform_homogeneous_molecule(res['H'], transformed_ligand_mol)
            transformed_ligand_mol = transform_molecule(t2, R2, transformed_ligand_mol)
            transformed_ligand_mol.SetProp('_Name', f'{uuid}_{score:.3f}')

            found_ligands.append(transformed_ligand_mol)

        return found_ligands


def main(protein_path, ligand_path, checkpoint, reduce, pockets_dir, pocket_radius, output_dir, device, args):
    if not protein_path.endswith('.pdb'):
        print(f'ERROR: input protein file should be in PDB format and with `.pdb` extension')
        return

    if not ligand_path.endswith('.sdf'):
        print(f'ERROR: reference ligand file should be in SDF format and with `.sdf` extension')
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

    model = dMaSIF(args).to(device)
    state_dict = torch.load(checkpoint)
    model.load_state_dict(state_dict['model_state_dict'])
    print(f'Loaded dMaSIF model from {checkpoint}')

    ligand = Chem.SDMolSupplier(ligand_path, sanitize=False)[0]
    with Chem.SDWriter(f'{output_dir}/{qid}_reference_ligand.sdf') as w:
        w.write(ligand)
    print(f'Loaded reference ligand from {ligand_path}')

    protein_data_list = clean_and_load_protein(qid, protein_path, reduce, output_dir, device)
    surfaces = compute_surfaces(
        protein_data_list,
        model=model,
        distance=args.distance,
        resolution=args.resolution,
        sup_sampling=args.sup_sampling,
        variance=args.variance,
    )
    for surface in surfaces:
        chain = surface['chain']
        np.save(f'{output_dir}/{qid}_surface_{chain}.npy', surface['coord'].cpu().detach().numpy())
    print(f'Loaded protein from {protein_path}')
    print(f'Detected {len(surfaces)} chains. Each chain will be processed separately')

    query_pockets = get_surface_pockets(ligand, surfaces, pocket_radius, device=device)
    for i, pocket in enumerate(query_pockets):
        np.save(f'{output_dir}/{qid}_query_pocket_{i}.npy', pocket['coord'].cpu().detach().numpy())
    print(f'Determined {len(query_pockets)} query pockets based on the reference ligand')

    library = Library(
        pockets_dir,
        distance_threshold=args.distance_threshold,
        ransac_n=args.ransac_n,
        max_iter=args.max_iter,
        max_validation=args.max_validation,
        icp=args.icp,
        scoring_checkpoint_path=args.scoring_checkpoint,
        device=args.device
    )
    print(f'Set up the library from {pockets_dir}')
    print()

    for i, patch in enumerate(query_pockets):
        print(f'Starting search for pocket {i}')

        candidates = library.global_search(patch, top_k=100)
        print(f'1. Global search completed: selected {len(candidates)} candidates')

        pairs = library.align(patch, candidates.uuid.values)
        print(f'2. Alignment completed')

        results = library.score(pairs)
        print(f'3. Scoring completed')

        ligands = library.return_ligands(results, args.n_candidates)
        output_candidates_path = f'{output_dir}/{qid}_candidates_{i}.sdf'
        with Chem.SDWriter(output_candidates_path) as w:
            for ligand in ligands:
                w.write(ligand)
        print(f'4. Top-{len(ligands)} are saved in {output_candidates_path}')
        print()


if __name__ == '__main__':
    main(
        protein_path=args.input_protein,
        ligand_path=args.reference_ligand,
        checkpoint=args.checkpoint,
        reduce=args.reduce,
        pockets_dir=args.pockets_dir,
        pocket_radius=args.pocket_radius,
        output_dir=args.output_dir,
        device=args.device,
        args=args,
    )
