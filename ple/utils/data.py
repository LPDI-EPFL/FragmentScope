import torch
import torch.nn.functional as F

from Bio.PDB import PDBParser, PDBIO
from Bio.PDB.Model import Model
from Bio.PDB.Chain import Chain
from Bio.PDB.Polypeptide import is_aa
from pathlib import Path
from rdkit import Chem
from typing import Callable, Union
from ple.constants import protein_atom_mapping, ligand_atom_mapping, bond_mapping


class TensorDict(dict):
    def __init__(self, **kwargs):
        super(TensorDict, self).__init__(**kwargs)

    def to(self, device):
        for k, v in self.items():
            # if torch.is_tensor(v):
            if hasattr(v, 'to'):
                self[k] = v.to(device)
        return self

    def cuda(self):
        return self.to('cuda')

    def cpu(self):
        return self.to('cpu')


def pdb_filter(struct, model_filter=lambda m: True, chain_filter=lambda c: True,
               residue_filter=lambda r: True, atom_filter=lambda a: True):

    for model in list(struct.get_models()):
        if model_filter(model):
            for chain in list(model.get_chains()):
                if chain_filter(chain):
                    for res in list(chain.get_residues()):
                        if residue_filter(res):
                            for atom in list(res.get_atoms()):
                                if not atom_filter(atom):
                                    res.detach_child(atom.id)
                        else:
                            chain.detach_child(res.id)
                else:
                    model.detach_child(chain.id)
        else:
            struct.detach_child(model.id)

    return struct


def remove_hetatm(infile, outfile):

    struct = PDBParser(QUIET=True).get_structure('', infile)
    struct = pdb_filter(struct, model_filter=lambda m: m.id == 0,
                        residue_filter=is_aa)
    io = PDBIO()
    io.set_structure(struct)
    io.save(str(outfile))


# def default_filter(res):
#     return is_aa(res) or (res.get_resname() in supported_ions)
def default_filter(res):
    return is_aa(res)


def prepare_pdb(pdb: Union[Path, Model, Chain],
                filter: Callable = default_filter,
                name: str = '') -> TensorDict:

    if isinstance(pdb, Path):
        # Read the input structure
        parser = PDBParser(QUIET=True)
        struct = parser.get_structure("pdb-structure", str(pdb))
        model = struct[0]  # in case there are several models
    else:
        model = pdb

    # Process atoms
    residues = [res for res in model.get_residues() if filter(res)]
    atoms = [a for res in residues for a in res.get_atoms()]

    coords = []
    types = []
    for atom in atoms:
        if atom.element in protein_atom_mapping:
            coords.append(torch.from_numpy(atom.get_coord()))
            types.append(protein_atom_mapping[atom.element])

    coords = torch.stack(coords)
    types_array = torch.zeros((len(types), len(protein_atom_mapping)))
    for i, t in enumerate(types):
        types_array[i, t] = 1.0

    # Create output dictionary
    protein = {
        "name": name,
        "atom_xyz": coords,
        "atomtypes": types_array,
        "batch_atoms": torch.zeros(len(coords), dtype=int),
    }
    # return protein
    return TensorDict(**protein)


def featurize_ligand(rdmol):
    coords = torch.from_numpy(rdmol.GetConformer().GetPositions()).float()

    types = [ligand_atom_mapping[x.GetSymbol()] for x in rdmol.GetAtoms()]
    types = F.one_hot(torch.tensor(types), num_classes=len(ligand_atom_mapping))
    bonds_src = torch.tensor([x.GetBeginAtomIdx() for x in rdmol.GetBonds()])
    bonds_dst = torch.tensor([x.GetEndAtomIdx() for x in rdmol.GetBonds()])
    bonds_types = [bond_mapping[str(x.GetBondType())] for x in rdmol.GetBonds()]
    bonds_types = bonds_types + bonds_types
    bonds_types = F.one_hot(torch.tensor(bonds_types), num_classes=len(bond_mapping))

    types = types.float()
    bonds_types = bonds_types.float()

    return {
        'xyz': coords,
        'types': types,
        'bonds': torch.cat([torch.stack([bonds_src, bonds_dst]),
                            torch.stack([bonds_dst, bonds_src])], dim=1),
        'bond_types': bonds_types
    }


def prepare_sdf(sdf: Union[Path, Chem.Mol]) -> TensorDict:
    if isinstance(sdf, Path):
        # Read the input structure
        rdmol = Chem.SDMolSupplier(str(sdf), sanitize=False)[0]
    else:
        rdmol = sdf
    return TensorDict(**featurize_ligand(rdmol))
