import numpy as np
import torch
import os

from Bio.PDB import PDBParser
from copy import deepcopy
from rdkit.Chem import MolFromPDBFile, MolFromMolFile, EditableMol, Conformer, Mol
from rdkit.Geometry import Point3D

from torch_geometric.data import Data

from pdb import set_trace

ATOM_TYPE2NUM = {"C": 0, "H": 1, "O": 2, "N": 3, "S": 4, "SE": 5}


def get_one_hot_atom_type(atom):
    zeros = [0] * len(ATOM_TYPE2NUM)
    zeros[ATOM_TYPE2NUM[atom.element]] = 1
    return zeros


class ProteinData(Data):
    def __init__(
        self,
        pdb_code=None,
        chain_id=None,
        atom_coords=None,
        atom_types=None,
        atom_batch=None,
        chemical_features=None,
        point_coords=None,
        point_batch=None,
        normals=None,
    ):
        super().__init__()
        self.pdb_code = pdb_code
        self.chain_id = chain_id
        self.atom_coords = atom_coords
        self.atom_types = atom_types
        self.atom_batch = atom_batch
        self.chemical_features = chemical_features
        self.point_coords = point_coords
        self.point_batch = point_batch
        self.normals = normals


def create_protein_structure_data(pdb_path, pdb_code, device, chain=None):
    # Parse protein pdb
    parser = PDBParser()
    protein_atom_coords = []
    protein_atom_types = []
    protein_structure = parser.get_structure('structure', pdb_path)

    for atom in protein_structure.get_atoms():
        if atom.get_parent().get_id()[0].strip() == '':
            protein_atom_coords.append(atom.get_coord().tolist())
            protein_atom_types.append(get_one_hot_atom_type(atom))

    return ProteinData(
        pdb_code=pdb_code,
        chain_id=chain,
        atom_coords=torch.tensor(protein_atom_coords, dtype=torch.float32),
        atom_types=torch.tensor(protein_atom_types, dtype=torch.float32),
    ).to(device)


def read_ligand_coordinates(path):
    mol = MolFromPDBFile(path)
    if mol is None:
        print(f'None molecule in {path}')
        raise Exception
    return mol.GetConformer().GetPositions()


def get_fragment_with_conformations(ligand_molecule, fragment_molecule: Mol):
    matches = ligand_molecule.GetSubstructMatches(fragment_molecule)
    for ids_to_keep in matches:
        ligand_coords = ligand_molecule.GetConformer().GetPositions()
        fragment_coords = ligand_coords[np.array(ids_to_keep)]
        fragment_conformer = Conformer()
        for i, (x, y, z) in enumerate(fragment_coords):
            fragment_conformer.SetAtomPosition(i, Point3D(x, y, z))

        fragment_molecule.AddConformer(fragment_conformer, assignId=True)

    return fragment_molecule


def get_closest_points(ligand_coords, surface_coords):
    # Get surface points closest to the ligand atoms
    x_i = ligand_coords[:, None, :]  # (M, 1, 3) ligand atoms
    y_j = surface_coords[None, :, :]  # (1, N, 3) protein surface points
    D_ij = ((x_i - y_j) ** 2).sum(axis=-1)  # (M, N) matrix of distances
    closest_points = D_ij.argmin(axis=1).flatten()  # (M,) idx of surf points that are closest to ligand atoms
    return closest_points


def get_pocket_points(surface_coords, surface_normals, closest_points, radius):
    # Get surface points belonging to the pocket
    x_i = surface_coords[closest_points][:, None, :]  # (M, 1, 3) protein points closest to ligand atoms
    x_j = surface_coords[None, :, :]  # (1, N, 3) all protein points
    n_i = surface_normals[closest_points][:, None, :]  # (M, 1, 3) normals of points closest to ligand atoms
    n_j = surface_normals[None, :, :]  # (1, N, 3) normals of all protein points

    D_ij = np.sqrt(((x_i - x_j) ** 2).sum(-1)) * ((2 - (n_i * n_j).sum(-1)) ** 2)  # (M, N) matrix of geodesic distances
    pocket_points = np.tile(np.arange(D_ij.shape[1]), (D_ij.shape[0], 1))[D_ij < radius]
    return np.unique(pocket_points)


def get_pocket_points_surface(surface_coords, surface_normals, closest_points, radius, radius_before):
    # Get surface points belonging to the pocket
    x_i = surface_coords[closest_points].view(1,3)
    #x_i = surface_coords[closest_points][:, None, :]  # (M, 1, 3) protein points closest to ligand atoms
    x_j = surface_coords[None, :, :]  # (1, N, 3) all protein points
    n_i = surface_normals[closest_points].view(1,3)#[closest_points][:, None, :]  # (M, 1, 3) normals of points closest to ligand atoms
    n_j = surface_normals[None, :, :]  # (1, N, 3) normals of all protein points

    D_ij = np.sqrt(((x_i - x_j) ** 2).sum(-1)) * ((2 - (n_i * n_j).sum(-1)) ** 2)  # (M, N) matrix of geodesic distances
    pocket_points = np.tile(np.arange(D_ij.shape[1]), (D_ij.shape[0], 1))[D_ij < radius]
    pocket_points_before = np.tile(np.arange(D_ij.shape[1]), (D_ij.shape[0], 1))[D_ij < radius_before ]


    add = set(pocket_points)-set(pocket_points_before)


    return list(add)
    #return np.unique(pocket_points)


def get_ligand_pocket_data_center_mass(ligand_coords, surface_coords, surface_normals, surface_embeddings,surface_mask, radius):
    #to check for the inverted pairs
    center_of_mass = torch.tensor(np.mean(ligand_coords, axis=0))
    x_i = center_of_mass.view(1, 3)[:, None, :]  # lig_c[:, None, :]
    y_j = surface_coords[None, :, :]
    D_ij = torch.sqrt(((x_i - y_j) ** 2).sum(axis=-1))
    min_values, min_positions = torch.min(D_ij[0], dim=0)

    if min_values < 5:
        pocket_points = get_pocket_points(surface_coords, surface_normals,min_positions , 5)

  #  closest_points = get_closest_points(ligand_coords, surface_coords)
  #  pocket_points = get_pocket_points(surface_coords, surface_normals, closest_points, radius)
        pocket_coords = surface_coords[pocket_points]
        pocket_normals = surface_normals[pocket_points]
        pocket_embeddings = surface_embeddings[pocket_points]
        pocket_mask = surface_mask[pocket_points]
        return pocket_coords, pocket_normals, pocket_embeddings, pocket_mask
    else:
        return None, None, None, None



def get_ligand_pocket_data(ligand_coords, surface_coords, surface_normals, surface_embeddings, surface_mask, radius):
    closest_points = get_closest_points(ligand_coords, surface_coords)
    pocket_points = get_pocket_points(surface_coords, surface_normals, closest_points, radius)
    pocket_coords = surface_coords[pocket_points]
    pocket_normals = surface_normals[pocket_points]
    pocket_embeddings = surface_embeddings[pocket_points]
    pocket_mask = surface_mask[pocket_points]
    return pocket_coords, pocket_normals, pocket_embeddings, pocket_mask


def get_global_embedding(coords, embeddings, averaging):
    if averaging == 'mean':
        return np.mean(embeddings, axis=0)
    elif averaging == 'center':
        center = np.mean(coords, axis=0).reshape(1, -1)
        distances = np.sum((coords - center) ** 2, axis=-1)
        center_idx = np.argmin(distances)
        return embeddings[center_idx]
    raise NotImplementedError


def get_pocket(pdb, pockets):
    coords_path = os.path.join(pockets, pdb, 'coords.npy')
    normals_path = os.path.join(pockets, pdb, 'normals.npy')
    embeddings_path = os.path.join(pockets, pdb, 'embeddings.npy')
    if not os.path.exists(coords_path):
        raise Exception(f'Path {coords_path} does not exist')
    if not os.path.exists(normals_path):
        raise Exception(f'Path {normals_path} does not exist')
    if not os.path.exists(embeddings_path):
        raise Exception(f'Path {embeddings_path} does not exist')

    coords = np.load(coords_path)
    normals = np.load(normals_path)
    embeddings = np.load(embeddings_path)

    return coords, normals, embeddings


def get_ligand(pdb, pdbbind):
    ligand_path = os.path.join(pdbbind, pdb, f'{pdb}_ligand.pdb')
    if not os.path.exists(ligand_path):
        raise Exception(f'Problem with reading ligand PDB={pdb}')

    ligand = MolFromPDBFile(ligand_path)
    return ligand


def get_fragment(fragment, pdb, pockets):
    fragment_path = os.path.join(pockets, pdb, fragment, f'{fragment}.pdb')
    if not os.path.exists(fragment_path):
        raise Exception(f'Problem with reading fragment={fragment} PDB={pdb}')

    return MolFromPDBFile(fragment_path)
