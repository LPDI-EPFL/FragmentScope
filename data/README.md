# Data Preparation

## Environment setup

* On Jed with Python 3.9.7: `bash setup.sh` 
* Ready environment: `/work/lpdi/users/ilia/venvs/fragdesign_jed`
* Protonation binary file: `REDUCE=/work/lpdi/users/ilia/tools/reduce`

## Downloading full PDB

1. Data directory on Jed scratch: `DATA=/scratch/igashov/FragDesignV2`
2. Define a list of relevant PDB files on [rcsb.org/search](https://www.rcsb.org/search)
```
QUERY: 
    ( Experimental Method = "X-RAY DIFFRACTION" OR Experimental Method = "ELECTRON MICROSCOPY" OR Experimental Method = "SOLID-STATE NMR" OR Experimental Method = "SOLUTION NMR" ) 
    AND Refinement Resolution <= 3 
    AND Entry Polymer Types = "Protein (only)" 
    AND Number of Distinct Non-polymer Entities >= 1
```
3. Download the list of files to `$DATA/pdb_ids.txt`
4. Download all files (managed to download 122012 files)
```shell
mkdir -p $DATA/pdb
bash batch_download.sh -f $DATA/pdb_ids.txt -O $DATA/pdb -p
```

5. Download precomputed 30% identity clusters:
```shell
wget https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-30.txt -O $DATA/clusters-by-entity-30.txt
```

## Processing PDB files

6. Download SMILES of all ligands from PDB
```shell
wget http://ligand-expo.rcsb.org/dictionaries/Components-smiles-oe.smi -O $DATA/ligand_expo_smiles.smi
```

7. Split PDB files in protein chains and ligands, clean and filter them, define interactions
```shell
python -W ignore process_pdb.py \
                 --pdb_dir $DATA/pdb \
                 --ligand_expo_smiles $DATA/ligand_expo_smiles.smi \
                 --out_chains_dir $DATA/chains \
                 --out_ligands_dir $DATA/ligands \
                 --out_interactions_table $DATA/interactions.csv \
                 --enable_resume
                 
                 
python -W ignore process_pdb.py \
                 --pdb_dir $DATA/pdb \
                 --ligand_expo_smiles $DATA/ligand_expo_smiles.smi \
                 --out_chains_dir $DATA/chains \
                 --out_ligands_dir $DATA/ligands \
                 --out_interactions_table $DATA/interactions.csv
```
8. Postfiltering based on ligand atom types and number of atoms
```shell
python postfiltering.py \
       --in_table $DATA/interactions.csv \
       --out_table $DATA/interactions_filtered.csv \
       --ligands_dir $DATA/ligands
```

## Splitting Data using HoloProt dataset for affinity prediction

9. Download [HoloProt data and splits](https://drive.google.com/file/d/1o0_0OM_2PykzQTXCYagdJA2w4zoE4AUt/view?usp=sharing) – save to `AFFINITY=/scratch/igashov/FragDesignV2/affinity`

10. Filter proteins and ligands, split to chains and detect interacting chains
```shell
python -W ignore process_affinity_data.py \
                 --pdbbind_dir $AFFINITY \
                 --out_chains_dir $AFFINITY/chains \
                 --out_ligands_dir $AFFINITY/ligands \
                 --out_interactions_table $AFFINITY/interactions.csv \
                 --enable_resume
```

11. Get mapping between PDB chain and entity ids (for clustering) for processed PDB files
```shell
python build_chain_entity_mapping.py $DATA/chains $DATA/chain2entity.json
```

12. Get mapping between PDB chain and entity ids (for clustering) for processed affinity data files
```shell
python build_chain_entity_mapping.py $AFFINITY/chains $AFFINITY/chain2entity.json
```

13. Match clusters to the existing data and perform splits:
```shell
python train_test_split.py \
        --pdb_interactions_path $DATA/interactions_filtered.csv \
        --aff_interactions_path $AFFINITY/interactions.csv \
        --pdb_entities_path $DATA/chain2entity.json \
        --aff_entities_path $AFFINITY/chain2entity.json \
        --aff_splits_path $AFFINITY/metadata/identity30_split.json \
        --clusters_path $DATA/clusters-by-entity-30.txt \
        --output_train_path $DATA/interactions_train.csv \
        --output_valid_path $DATA/interactions_valid.csv \
        --output_test_path $DATA/interactions_test.csv > $DATA/data_split_stats.txt
```

## Protonation
```shell
python protonate.py --in_dir $DATA/chains --out_dir $DATA/chains_protonated --reduce $REDUCE
python protonate.py --in_dir $AFFINITY/chains --out_dir $AFFINITY/chains_protonated --reduce $REDUCE
```

## Check that the resulting files are correct
```shell
DATA=/scratch/igashov/FragDesign
python tests.py $DATA/chains $DATA/chains_protonated $DATA/tests_output
```

## Final results
Directories `$DATA/chains_protonated`, `$DATA/ligands` and tables `interactions_*.csv` 
were copied to `/work/lpdi/users/ilia/FragDesign/datasets` so that we could access them from `izar`.

## Fragmentation

To split the ligands in fragments, use the following snippet:

```python
from rdkit import Chem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdmolops import FragmentOnBRICSBonds, GetMolFrags


def clean_fragment(mol):
    emol = Chem.EditableMol(mol)
    for i in range(mol.GetNumAtoms())[::-1]:
        if mol.GetAtomWithIdx(i).GetAtomicNum() == 0:
            emol.RemoveAtom(i)
    return emol.GetMol()


def get_BRICS_fragments(mol):
    fragments = []

    for frag in GetMolFrags(FragmentOnBRICSBonds(mol), asMols=True):
        frag = clean_fragment(frag)
        try:
            Chem.SanitizeMol(frag)
        except:
            continue
        if 60 < ExactMolWt(frag) <= 300 and frag.GetNumAtoms() > 2:
            fragments.append(frag)

    return fragments
```