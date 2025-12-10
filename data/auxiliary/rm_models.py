import os
import multiprocessing
import sys
import prody

from tqdm import tqdm

OLD_CHAINS_DIR = sys.argv[1]
NEW_CHAINS_DIR = sys.argv[2]
MODE = sys.argv[3]
STARTING = sys.argv[4]


def save_first_model(fname):
    if fname.endswith('.pdb') and fname.count('_') == 1:
        old_chain_path = f'{OLD_CHAINS_DIR}/{fname}'
        new_chain_path = f'{NEW_CHAINS_DIR}/{fname}'
        data = prody.parsePDB(old_chain_path)
        # if len(data.getCoordsets()) != 1:
        csid = data.getACSIndex()
        prody.writePDB(new_chain_path, data, csets=csid)


if __name__ == '__main__':
    os.makedirs(NEW_CHAINS_DIR, exist_ok=True)
    filenames = os.listdir(OLD_CHAINS_DIR)

    if MODE == 'parallel':
        num_processes = multiprocessing.cpu_count()
        pool = multiprocessing.Pool(num_processes)
        _ = list(tqdm(pool.imap(save_first_model, filenames), total=len(filenames)))
        pool.close()
    elif MODE == 'sequential':
        for filename in tqdm(filenames):
            if filename.startswith(STARTING):
                save_first_model(filename)
    else:
        raise NotImplementedError
