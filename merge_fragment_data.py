import argparse
import pandas as pd
import os
import torch

from general_utils import disable_rdkit_logging
from rdkit import Chem
from tqdm import tqdm

from pdb import set_trace

p = argparse.ArgumentParser()
p.add_argument('--patches', action='store', type=str,  required=True)


def main(output_dir):
    index_dir = f'{output_dir}/index'
    patches_dir = f'{output_dir}/patches'
    fragments_dir = f'{output_dir}/fragments'

    indices = sorted([
        int(fname.split('.')[0])
        for fname in os.listdir(index_dir)
        if fname.endswith('.csv') and fname.split('.')[0].isdigit()
    ])
    print(f'Found {len(indices)} shards')

    # Fragments
    with Chem.SDWriter(f'{output_dir}/fragments.sdf') as w:
        for i in tqdm(indices, desc='fragments'):
            supp = Chem.SDMolSupplier(f'{fragments_dir}/{i}.sdf', sanitize=False)
            for mol in supp:
                w.write(mol)

    # Patches
    all_patches = []
    for i in tqdm(indices, desc='patches'):
        all_patches += torch.load(f'{patches_dir}/{i}.pt', map_location='cpu')
    torch.save(all_patches, f'{output_dir}/patches.pt')

    # Index table
    index_table = pd.concat([
        pd.read_csv(f'{index_dir}/{i}.csv')
        for i in tqdm(indices, desc='index')
    ]).reset_index(drop=True)
    index_table['uuid'] = index_table.index
    index_table.to_csv(f'{output_dir}/index.csv', index=False)


if __name__ == '__main__':
    disable_rdkit_logging()
    args = p.parse_args()
    main(output_dir=args.patches)
