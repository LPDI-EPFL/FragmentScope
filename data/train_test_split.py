import argparse
import pandas as pd
import json


def get_interaction_entity(row, entities):
    pdb = row['pdb']
    chain = row['chain']
    entity = entities.get(pdb, {}).get(chain)
    return entity


def get_interaction_cluster(row, clusters):
    pdb = row['pdb'].upper()
    entity = row['entity']
    cluster = clusters.get(pdb.upper(), {}).get(entity)
    return cluster


def split(
        pdb_interactions_path,
        aff_interactions_path,
        pdb_entities_path,
        aff_entities_path,
        aff_splits_path,
        clusters_path,
        output_train_path,
        output_valid_path,
        output_test_path,
):
    pdb_interactions = pd.read_csv(pdb_interactions_path)
    aff_interactions = pd.read_csv(aff_interactions_path)

    pdb_entities = json.load(open(pdb_entities_path))
    aff_entities = json.load(open(aff_entities_path))
    aff_splits = json.load(open(aff_splits_path))

    clusters = {}
    with open(clusters_path) as f:
        for clust, line in enumerate(f.readlines()):
            for item in line.strip().split():
                if item.count('_') == 1:
                    pdbid, entity = item.split('_')
                    clusters.setdefault(pdbid, {})
                    clusters[pdbid][entity] = clust

    pdb_interactions['ligand_code'] = pdb_interactions['ligand'].str.split('_').str.get(0)
    pdb_interactions['entity'] = pdb_interactions.apply(lambda row: get_interaction_entity(row, pdb_entities), axis=1)
    pdb_interactions['cluster'] = pdb_interactions.apply(lambda row: get_interaction_cluster(row, clusters), axis=1)
    pdb_interactions = pdb_interactions[pdb_interactions.cluster.notna()]

    aff_interactions['entity'] = aff_interactions.apply(lambda row: get_interaction_entity(row, aff_entities), axis=1)
    aff_interactions['cluster'] = aff_interactions.apply(lambda row: get_interaction_cluster(row, clusters), axis=1)

    aff_cluster_splits = {
        s: aff_interactions[aff_interactions.pdb.isin(pdbs)].cluster.dropna().astype(int).unique().tolist()
        for s, pdbs in aff_splits.items()
    }
    pdb_interactions['split'] = pdb_interactions.cluster.apply(
        lambda c: (
            None if pd.isna(c) else
            'test' if int(c) in aff_cluster_splits['test'] else
            'valid' if int(c) in aff_cluster_splits['valid'] else
            'train'
        )
    )

    train_clusters = set(pdb_interactions[pdb_interactions.split == 'train'].cluster.unique())
    valid_clusters = set(pdb_interactions[pdb_interactions.split == 'valid'].cluster.unique())
    test_clusters = set(pdb_interactions[pdb_interactions.split == 'test'].cluster.unique())

    train_pdbs = set(pdb_interactions[pdb_interactions.split == 'train'].pdb.unique())
    valid_pdbs = set(pdb_interactions[pdb_interactions.split == 'valid'].pdb.unique())
    test_pdbs = set(pdb_interactions[pdb_interactions.split == 'test'].pdb.unique())

    train_ligands = set(pdb_interactions[pdb_interactions.split == 'train'].ligand_code.unique())
    valid_ligands = set(pdb_interactions[pdb_interactions.split == 'valid'].ligand_code.unique())
    test_ligands = set(pdb_interactions[pdb_interactions.split == 'test'].ligand_code.unique())

    print('Data points:')
    print('Train:', len(pdb_interactions[pdb_interactions.split == 'train']))
    print('Valid:', len(pdb_interactions[pdb_interactions.split == 'valid']))
    print('Test:', len(pdb_interactions[pdb_interactions.split == 'test']))
    print()

    print('Unique clusters:')
    print('Train:', len(train_clusters))
    print('Valid:', len(valid_clusters))
    print('Test:', len(test_clusters))
    print()

    print('Unique PDBs:')
    print('Train:', len(train_pdbs))
    print('Valid:', len(valid_pdbs))
    print('Test:', len(test_pdbs))
    print()

    print('Unique ligands:')
    print('Train:', len(train_ligands))
    print('Valid:', len(valid_ligands))
    print('Test:', len(test_ligands))
    print()

    print('Clusters overlap:')
    print('Train/test:', len(train_clusters & test_clusters))
    print('Train/valid:', len(train_clusters & valid_clusters))
    print('Test/valid:', len(test_clusters & valid_clusters))
    print()

    print('PDBs overlap:')
    print('Train/test:', len(train_pdbs & test_pdbs))
    print('Train/valid:', len(train_pdbs & valid_pdbs))
    print('Test/valid:', len(test_pdbs & valid_pdbs))
    print()

    print('Ligands overlap:')
    print('Train/test:', len(train_ligands & test_ligands))
    print('Train/valid:', len(train_ligands & valid_ligands))
    print('Test/valid:', len(test_ligands & valid_ligands))
    print()

    pdb_interactions[pdb_interactions.split == 'train'].to_csv(output_train_path, index=False)
    pdb_interactions[pdb_interactions.split == 'valid'].to_csv(output_valid_path, index=False)
    pdb_interactions[pdb_interactions.split == 'test'].to_csv(output_test_path, index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pdb_interactions_path', action='store', type=str, required=True)
    parser.add_argument('--aff_interactions_path', action='store', type=str, required=True)
    parser.add_argument('--pdb_entities_path', action='store', type=str, required=True)
    parser.add_argument('--aff_entities_path', action='store', type=str, required=True)
    parser.add_argument('--aff_splits_path', action='store', type=str, required=True)
    parser.add_argument('--clusters_path', action='store', type=str, required=True)
    parser.add_argument('--output_train_path', action='store', type=str, required=True)
    parser.add_argument('--output_valid_path', action='store', type=str, required=True)
    parser.add_argument('--output_test_path', action='store', type=str, required=True)
    args = parser.parse_args()

    split(
        pdb_interactions_path=args.pdb_interactions_path,
        aff_interactions_path=args.aff_interactions_path,
        pdb_entities_path=args.pdb_entities_path,
        aff_entities_path=args.aff_entities_path,
        aff_splits_path=args.aff_splits_path,
        clusters_path=args.clusters_path,
        output_train_path=args.output_train_path,
        output_valid_path=args.output_valid_path,
        output_test_path=args.output_test_path,
    )
