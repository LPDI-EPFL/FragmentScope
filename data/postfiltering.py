import argparse
import os
import pandas as pd

from rdkit import rdBase, RDLogger
from rdkit.Chem import AllChem
from tqdm import tqdm
from const import ALLOWED_PROTEIN_RESIDUES, MOAD_INVALID_COMPOUNDS, MANUALLY_FILTERED_OUT

from pdb import set_trace


ALLOWED_LIGAND_ATOMS = [
    'P', 'As', 'Se', 'O', 'S', 'Mg', 'N', 'C', 'Cl', 'I', 'B', 'Fe', 'Br', 'F',
]


def is_valid(molecule, ligand_code):
    if ligand_code in ALLOWED_PROTEIN_RESIDUES:
        return False

    if ligand_code in MOAD_INVALID_COMPOUNDS:
        return False

    if ligand_code in MANUALLY_FILTERED_OUT:
        return False

    if molecule.GetNumAtoms() <= 3:
        return False

    for atom in molecule.GetAtoms():
        if atom.GetSymbol() not in ALLOWED_LIGAND_ATOMS:
            return False

    return True


def process(in_table_path, out_table_path, ligands_dir):
    table = pd.read_csv(in_table_path)

    print(f'Going to process {len(table)} interactions')
    pdb_list = table.pdb.unique()
    pdb2name2validity = dict()
    for i, pdb in enumerate(tqdm(pdb_list)):
        ligands_path = os.path.join(ligands_dir, f'{pdb.upper()}.sdf')
        supp = AllChem.SDMolSupplier(ligands_path, sanitize=False)
        for molecule in supp:
            name = molecule.GetProp('_Name')
            ligand_code = name.split('_')[0]
            pdb2name2validity.setdefault(pdb, dict())[name] = is_valid(molecule, ligand_code)

    table['is_valid'] = table.apply(
        lambda row: pdb2name2validity.get(row['pdb'], dict()).get(row['ligand'], False),
        axis=1,
    )
    table['contact_percentage'] = table['n_contact_atoms'] / table['n_atoms']
    table.loc[table['contact_percentage'] < 0.5, 'is_valid'] = False
    table.loc[table['bonds_src'] == 'RDKit', 'is_valid'] = False

    n_valid = len(table[table.is_valid])
    n_invalid = len(table[~table.is_valid])
    print(f'Found {n_valid} valid and {n_invalid} invalid ligands')

    table[table['is_valid']].to_csv(out_table_path, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--in_table', action='store', type=str, required=True)
    parser.add_argument('--out_table', action='store', type=str, required=True)
    parser.add_argument('--ligands_dir', action='store', type=str, required=True)
    args = parser.parse_args()

    # Disable ProDy and RDKit logs
    RDLogger.logger().setLevel(RDLogger.ERROR)
    rdBase.DisableLog('rdApp.error')

    process(
        in_table_path=args.in_table,
        out_table_path=args.out_table,
        ligands_dir=args.ligands_dir,
    )
