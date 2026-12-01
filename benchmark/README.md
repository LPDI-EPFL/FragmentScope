# Benchmark 

To recreate benchamark the scripts as well as the 'ground-truth' sets of fragments and corresponding targets are provided.

## Requirements

- The FragmentScope environment and the downloaded data (see the main README).
- [TM-align](https://zhanggroup.org/TM-align/) on your `PATH`, or its location set in `TMALIGN`.

## Run

From the repository root:

```bash
bash benchmark/run_benchmark.sh                  # example target 1iqm
TARGET=xxxx bash benchmark/run_benchmark.sh      # another target
sbatch benchmark/run_benchmark.sh                # on a SLURM cluster
```

Results are saved to `benchmark/results/<target>/`.

## Input format for a target

```
benchmark/examples/<target>/
├── <target>.pdb         # query protein
├── <target>_lig.sdf     # query ligand (defines the pocket)
├── homologs.csv         # homologous structures
├── proteins/            # homolog PDB files
└── ligands/             # homolog ligand SDF files
```
