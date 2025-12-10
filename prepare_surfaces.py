import argparse
import os
import torch

from ple.protein_ligand_encoder import dMasifSearch
from tqdm import tqdm
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root_dir', action='store', type=str, required=True)
parser.add_argument('--in_dir', action='store', type=str, required=True)
parser.add_argument('--checkpoint', action='store', type=str, required=True)
parser.add_argument('--device', action='store', type=str, required=True)
args = parser.parse_args()

model_name = args.checkpoint.split('/')[-1]
output_dir = os.path.join(args.root_dir, model_name, 'surfaces')

os.makedirs(output_dir, exist_ok=True)
print(f'Surfaces will be saved in {output_dir}')

# Loading dMaSIF model
model = dMasifSearch.load_from_checkpoint(args.checkpoint, map_location=args.device)
model.to(args.device)
model.eval()
print(f'Loaded dMaSIF model {args.checkpoint}')

# Computing surfaces
for fname in tqdm(os.listdir(args.in_dir)):
    pdb_code = fname.split('.')[0]
    pdb_path = os.path.join(args.in_dir, fname)
    output_path = os.path.join(output_dir, f'{pdb_code}.pt')

    if os.path.exists(output_path):
        continue

    try:
        protein = model.encode_protein(Path(pdb_path), faces=True)
    except Exception as e:
        print(f'Failed to compute surface for {pdb_path}: {e}')
        continue

    # Writing data
    output_data = {
        'coord': protein['xyz'].cpu().detach(),
        'normals': protein['normals'].cpu().detach(),
        'embeddings': protein['desc'].cpu().detach(),
    }
    torch.save(output_data, output_path)
