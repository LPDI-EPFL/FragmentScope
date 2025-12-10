# Fragment-based small molecules design pipeline

Full pipeline with each step-by-step performed in a notebook 
```shell
./notebook/FullPipeline.ipynb
```
It covers 7 steps:

1. Fragment placement with the FragmentScope 

2. Fragment polishing : removing fragments which are substructes of known to the target compounds\
(The step requires a .csv file (FS_DATABASE)  with PDB IDs of the homologous structures)

3. Fragment pairing \
(An adjustable parameter: PAIR_DIST_THRESH Minimum distance between two fragments (in Angstrom))

4. Linking fragments\
(An adjustable parameter: number of linkers: N_LINKS)

5. Ligand filtering\
Checks that designed compounds includes fragments, and they linked 

6. Spacelight\
Search in the Enamine Real Database\
Note: the license is required 

7. Optimization and docking (openbabel, gnina)\
Additional steps to redock the compounds and optimise the geomtery with the force-filed.


The notebook uses the scripts from the folder
```shell
./scipts *
```


