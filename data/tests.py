import argparse
import json
import os
import multiprocessing
import sys
import prody

from tqdm import tqdm

CHAINS_DIR = sys.argv[1]
CHAINS_PROTONATED_DIR = sys.argv[2]
OUTPUT_DIR = sys.argv[3]


def check_protonation(fname):
    chain_path = f'{CHAINS_DIR}/{fname}'
    chain_protonated_path = f'{CHAINS_PROTONATED_DIR}/{fname}'
    is_correct = os.path.getsize(chain_path) <= os.path.getsize(chain_protonated_path)
    return None if is_correct else chain_protonated_path


def check_models_and_chains(fname):
    chain_path = f'{CHAINS_DIR}/{fname}'
    data = prody.parsePDB(chain_path)
    n_models = len(data.getCoordsets())
    n_chains = len(set(data.getChids()))
    return [
        None if n_models == 1 else chain_path,
        None if n_chains == 1 else chain_path,
    ]


def main(chains_dir, chains_protonated_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    chain_file_names = os.listdir(chains_dir)
    print(f'Found {len(chain_file_names)} files in {chains_dir}')
    print(f'Found {len(os.listdir(chains_protonated_dir))} files in {chains_protonated_dir}')

    num_processes = multiprocessing.cpu_count()
    print('Number of processes:', num_processes)

    print('Checking protonation results...')
    pool = multiprocessing.Pool(num_processes)
    result_list = list(tqdm(pool.imap(check_protonation, chain_file_names), total=len(chain_file_names)))
    pool.close()

    bad_files = [f for f in result_list if f is not None]
    bad_files_out = f'{output_dir}/bad_protonated_files.json'
    print(f'Found {len(bad_files)} bad files. Will save to {bad_files_out}')
    with open(bad_files_out, 'w') as f:
        json.dump(bad_files, f)

    print(f'Checking number of models and chains in {chains_dir}')
    pool = multiprocessing.Pool(2)
    result_list = list(tqdm(pool.imap(check_models_and_chains, chain_file_names), total=len(chain_file_names)))
    pool.close()

    bad_models_files = [x[0] for x in result_list if x[0] is not None]
    bad_chains_files = [x[1] for x in result_list if x[1] is not None]
    bad_models_files_out = f'{output_dir}/multiple_models.json'
    bad_chains_files_out = f'{output_dir}/multiple_chains.json'

    print(f'Found {len(bad_models_files)} files with multiple models. Will save to {bad_models_files_out}')
    with open(bad_models_files_out, 'w') as f:
        json.dump(bad_models_files, f)

    print(f'Found {len(bad_chains_files)} files with multiple chains. Will save to {bad_chains_files_out}')
    with open(bad_chains_files_out, 'w') as f:
        json.dump(bad_chains_files, f)


if __name__ == '__main__':
    main(CHAINS_DIR, CHAINS_PROTONATED_DIR, OUTPUT_DIR)
