import argparse
import pandas as pd
import os

from tqdm import tqdm

from pdb import set_trace

p = argparse.ArgumentParser()
p.add_argument('--profile_dir', action='store', type=str,  required=True)


def main(profile_dir):
    indices = sorted([
        int(fname.split('.')[0].split('_')[1])
        for fname in os.listdir(profile_dir)
        if fname.endswith('.csv') and fname.startswith('plip')
    ])
    print(f'Found {len(indices)} shards')

    # Index table
    index_table = pd.concat([
        pd.read_csv(f'{profile_dir}/plip_{i}.csv')
        for i in tqdm(indices, desc='index')
    ]).reset_index(drop=True)
    index_table.to_csv(f'{profile_dir}.csv', index=False)


if __name__ == '__main__':
    args = p.parse_args()
    main(profile_dir=args.profile_dir)
