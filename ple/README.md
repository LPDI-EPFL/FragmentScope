# Training the protein–ligand encoder (PLE)

The PLE produces surface descriptors for proteins and atom descriptors for ligands in a shared space, so that interacting surface points and ligand atoms end up with similar descriptors. 
FragmentScope uses these descriptors to build its databases and run searches.

A **pre-trained model** is available at **[Zenodo DOI — TODO]**. You only need this page to retrain the model.

## Model

- **Surface encoder:** dMaSIF (`surface_encoder/`). It works on protein surface point clouds with curvature and chemical features.
- **Ligand encoder:** a GNN over ligand atoms and bonds (`ligand_encoder/`).
- **Loss:** contrastive. Surface points within `thresh` Å of a ligand atom are positives. Negatives are drawn from other binding sites, from pocket-like non-binding regions and from convex non-binding regions.

## Data

The training data can be downloaded from **[Zenodo DOI — TODO]** or rebuilt with [`data/README.md`](../data/README.md). It has this layout:

```
<datadir>/
├── chains_protonated/     # <PDBID>_<CHAIN>.pdb
├── ligands/               # <PDBID>.sdf
└── interactions_{train,valid,test}.csv
```

The data is split by 30% sequence identity. Each training example is one cluster of similar proteins.

## Configuration

The config used in the paper is [`configs/fragmentscope_ple.yaml`](configs/fragmentscope_ple.yaml). Set `dataset_params.datadir` to your data folder before training.

## Train

Run these commands from the repository root:

```bash
conda activate fragmentscope
python -m ple.train --config ple/configs/fragmentscope_ple.yaml           # train
python -m ple.train --config ple/configs/fragmentscope_ple.yaml --debug   # quick test
python -m ple.train --config ple/configs/fragmentscope_ple.yaml --resume <run_name>
```

Checkpoints are saved to `<logdir>/<run_name>/checkpoints/` (`last.ckpt` plus the best 5 by validation loss). Logs go to Weights & Biases. Set `wandb_params.mode: offline` to train without an account.


## Use a trained model

Pass the `.ckpt` file to the search scripts with `--checkpoint`, or load it in Python:

```python
from pathlib import Path
from ple.protein_ligand_encoder import dMasifSearch

model = dMasifSearch.load_from_checkpoint("model.ckpt", map_location="cuda:0").eval()
protein = model.encode_protein(Path("examples/2474_protein.pdb"))   # protein['desc']
ligand  = model.encode_ligand(Path("examples/2474_fragment.sdf"))   # ligand['desc']
```
