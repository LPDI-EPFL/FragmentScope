import pandas as pd
import random
import torch

from Bio.PDB import PDBParser
from abc import abstractmethod
from collections import defaultdict
from pathlib import Path
from rdkit import Chem
from tqdm import tqdm
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch

from ple.utils.data import featurize_ligand
from ple.utils.apbs import compute_electrostatics

from pdb import set_trace


class PDBDataset(Dataset):
    def __init__(self, datadir, split, transform=None):

        self.pdb_dir = Path(datadir, "chains_protonated")
        self.sdf_dir = Path(datadir, "ligands")
        self.transform = transform

        # load interaction csv
        csv_file = Path(datadir, f"interactions_{split}.csv")
        table = pd.read_csv(csv_file)
        table = table[
            ['pdb', 'chain', 'ligand', 'bonds_src', 'entity', 'cluster',
             'split', 'is_valid']]

        self.clusters = {}
        for pdbid, chain, ligand, bonds_src, entity, cluster, split, is_valid in tqdm(table.values):

            if not is_valid:
                continue

            cluster = int(float(cluster))

            pdb_file = Path(self.pdb_dir, f"{pdbid}_{chain}.pdb")
            if not cluster in self.clusters:
                self.clusters[cluster] = defaultdict(set)
            self.clusters[cluster][pdb_file].add(ligand)
            # if cluster in self.clusters:
            #     self.clusters[cluster][pdb_file].append(sdf_file)
            #     # if pdb_file in self.clusters[cluster]:
            #     #     self.clusters[cluster][pdb_file].append(sdf_file)
            #     # else:
            #     #     self.clusters[cluster][pdb_file] = [sdf_file]
            # else:
            #     self.clusters[cluster] = defaultdict(list)
            #     self.clusters[cluster][pdb_file].append(sdf_file)

        self.cluster_ids = list(self.clusters.keys())

        # ### DEBUG
        # clusters_new = {}
        # for cluster_id, cluster in self.clusters.items():
        #     outfile = Path(self.processed_dir, f"cluster_{cluster_id}.pt")
        #     if outfile.exists():
        #         clusters_new[cluster_id] = cluster
        # self.clusters = clusters_new
        # self.cluster_ids = list(self.clusters.keys())
        # return
        # ####

    @abstractmethod
    def _process_item(self, pdb_file, ligand_names):
        pass

    def __len__(self):
        return len(self.clusters)

    def _select_from_cluster(self, cluster):
        sel_idx = random.randint(0, len(cluster.keys()) - 1)
        return list(cluster.items())[sel_idx]

    def __getitem__(self, idx):
        try:
            cluster = self.clusters[self.cluster_ids[idx]]
            pdb_file, ligand_names = self._select_from_cluster(cluster)
            item = self._process_item(pdb_file, ligand_names)

            if self.transform:
                item = self.transform(item)

        except (KeyError, ValueError, RuntimeError, FileNotFoundError) as e:
            # except (KeyError, ValueError, FileNotFoundError) as e:
            print(type(e).__name__, e)
            # replace bad item with a random one
            rand_idx = random.randint(0, len(self) - 1)
            item = self[rand_idx]

        return item

    @classmethod
    def collate_fn(cls, batch):

        # # PyTorch Geometric objects
        # if isinstance(batch[0], Data):
        #     return Batch.from_data_list(batch)

        out = {}
        for prop in batch[0].keys():

            # PyTorch Geometric objects
            if isinstance(batch[0][prop], Data):
                out[prop] = Batch.from_data_list([x[prop] for x in batch])

            elif prop == 'name':
                out[prop] = [x[prop] for x in batch]

            elif 'batch' in prop:
                out[prop] = torch.cat([i * torch.ones(len(x[prop]), dtype=int)
                                       for i, x in enumerate(batch)], dim=0)

            elif prop == "ligand_bonds":
                idx_offset = torch.tensor([0] + [sum(x["ligand_sizes"]) for x in batch]).cumsum(0)
                out[prop] = torch.cat([x[prop] + idx_offset[i] for i, x in enumerate(batch)], dim=1)

            elif prop == "ligand_mask":
                idx_offset = torch.tensor([0] + [len(x["ligand_sizes"]) for x in batch]).cumsum(0)
                out[prop] = torch.cat([x[prop] + idx_offset[i] for i, x in enumerate(batch)])

            else:
                out[prop] = torch.cat([x[prop] for x in batch], dim=0)

        return out


class SiteDataset(PDBDataset):
    def __init__(self, datadir, split, surface_fn, transform=None):
        self.surface_fn = surface_fn
        super().__init__(datadir, split, transform)

    def _process_item(self, pdb_file, ligand_names):
        parser = PDBParser(QUIET=True)
        model = parser.get_structure("", str(pdb_file))[0]

        protein = self.surface_fn(model)
        protein["batch"] = torch.zeros(len(protein['xyz']), dtype=int)
        protein['name'] = pdb_file.name

        # Compute surface point cloud and pocket labels
        sdf_file = Path(self.sdf_dir, f"{pdb_file.stem.split('_')[0]}.sdf")
        for rdmol in Chem.SDMolSupplier(str(sdf_file), sanitize=False):

            if rdmol.GetProp("_Name") not in ligand_names:
                continue

            ligand = featurize_ligand(rdmol)

            if ligand['xyz'].size(0) <= 1:
                continue  # no ligand found

            # compute labels
            protein = self.add_labels(protein, ligand['xyz'])

        return protein

    @classmethod
    def add_labels(cls, protein, ligand_coords, threshold=5.0):
        """ Compute pocket labels """

        # Note: num_workers > 0 doesn't work with cuda operations
        # if torch.cuda.is_available():
        #     protein = protein.cuda()
        #     ligand_coords = ligand_coords.cuda()

        # compute pocket labels
        protein['pocket'] = torch.cdist(
            protein['xyz'], ligand_coords).min(-1).values <= threshold

        return protein


class SearchDataset(PDBDataset):
    def __init__(self, datadir, split, surface_fn, transform=None):
        self.surface_fn = surface_fn
        super().__init__(datadir, split, transform)

    def _process_item(self, pdb_file, ligand_names):
        parser = PDBParser(QUIET=True)
        model = parser.get_structure("", str(pdb_file))[0]

        sample = self.surface_fn(model)
        sample["batch"] = torch.zeros(len(sample['xyz']), dtype=int)
        sample['name'] = pdb_file.name

        # Compute surface point cloud and pocket labels
        ligand_coords = []
        ligand_types = []
        ligand_bonds = []
        ligand_bond_types = []
        sdf_file = Path(self.sdf_dir, f"{pdb_file.stem.split('_')[0]}.sdf")
        for rdmol in Chem.SDMolSupplier(str(sdf_file), sanitize=False):

            if rdmol.GetProp("_Name") not in ligand_names:
                continue

            ligand = featurize_ligand(rdmol)

            # assert there is contact
            assert torch.any(torch.cdist(sample['atom_xyz'], ligand['xyz']) <= 5.0)

            ligand_coords.append(ligand['xyz'])
            ligand_types.append(ligand['types'])
            ligand_bonds.append(ligand['bonds'])
            ligand_bond_types.append(ligand['bond_types'])

        assert len(ligand_coords) >= 1, "no ligand found"

        idx_offset = [0]
        for coord in ligand_coords:
            idx_offset.append(idx_offset[-1] + len(coord))

        sample["ligand_xyz"] = torch.cat(ligand_coords, dim=0)
        sample["ligand_types"] = torch.cat(ligand_types, dim=0)
        sample["ligand_bonds"] = torch.cat(
            [x + idx_offset[i] for i, x in enumerate(ligand_bonds)], dim=1)
        sample["ligand_bond_types"] = torch.cat(ligand_bond_types)
        sample["ligand_batch"] = torch.zeros(len(sample["ligand_xyz"]))
        sample["ligand_sizes"] = torch.tensor([len(x) for x in ligand_coords])
        sample["ligand_mask"] = torch.arange(
            len(ligand_coords)).repeat_interleave(sample["ligand_sizes"])

        # sanity check: bonds should only connect atoms in the same molecule
        assert torch.all(sample["ligand_mask"][sample["ligand_bonds"][0]] ==
                         sample["ligand_mask"][sample["ligand_bonds"][1]])

        return sample


class ProcessedPDBDataset(Dataset):
    def __init__(self, raw_dir, split, processed_dir=None, transform=None,
                 one_file_per_cluster=False):

        self.pdb_dir = Path(raw_dir, "chains_protonated")
        self.sdf_dir = Path(raw_dir, "ligands")
        self.processed_dir = processed_dir if processed_dir is not None else Path(raw_dir, 'processed')
        self.transform = transform
        self.split = split
        self.one_file_per_cluster = one_file_per_cluster
        self.clusters = None
        self.cluster_ids = None
        self.create_clusters(raw_dir, split)

        # Run pre-processing
        if not self.processed_dir.exists():
            self.processed_dir.mkdir(exist_ok=True)

        self.preprocess()

        if not self.one_file_per_cluster:
            self.data = torch.load(self.processed_filename)

    def create_clusters(self, raw_dir, split):
        # load interaction csv
        csv_file = Path(raw_dir, f"interactions_{split}.csv")
        table = pd.read_csv(csv_file)
        table = table[
            ['pdb', 'chain', 'ligand', 'bonds_src', 'entity', 'cluster',
             'split', 'is_valid']
        ]

        self.clusters = {}
        for pdbid, chain, ligand, bonds_src, entity, cluster, split, is_valid in tqdm(table.values):

            if not is_valid:
                continue

            cluster = int(float(cluster))

            pdb_file = Path(self.pdb_dir, f"{pdbid}_{chain}.pdb")
            if not cluster in self.clusters:
                self.clusters[cluster] = defaultdict(set)
            self.clusters[cluster][pdb_file].add(ligand)

        self.cluster_ids = list(self.clusters.keys())

    @property
    def processed_filename(self):
        return Path(self.processed_dir, f'all_clusters_{self.split}.pt')

    def preprocess(self):

        if not self.one_file_per_cluster and self.processed_filename.exists():
            return

        all_clusters = []
        for cluster_id, cluster in tqdm(self.clusters.items()):
            outfile = Path(self.processed_dir, f"cluster_{cluster_id}.pt")

            if outfile.exists():
                continue

            processed = []
            for pdb_file, ligand_names in cluster.items():
                try:
                    processed.append(
                        self._process_item(pdb_file, ligand_names)
                    )
                except (RuntimeError, FileNotFoundError) as e:
                    print(e)
                    continue

            # Save result
            if self.one_file_per_cluster:
                torch.save(processed, outfile)
            else:
                all_clusters.append(processed)

        if not self.one_file_per_cluster:
            torch.save(all_clusters, self.processed_filename)

    def __len__(self):
        return len(self.clusters)

    def __getitem__(self, idx):
        if self.one_file_per_cluster:
            cluster = torch.load(
                Path(self.processed_dir, f"cluster_{self.cluster_ids[idx]}.pt")
            )
        else:
            cluster = self.data[idx]

        if len(cluster) == 0:
            new_idx = random.randint(0, self.__len__())
            return self.__getitem__(new_idx)

        sel_idx = random.randint(0, len(cluster) - 1)
        item = cluster[sel_idx]

        if self.transform:
            item = self.transform(item)

        return item


class ElectrostaticsDataset(ProcessedPDBDataset):
    def __init__(self, raw_dir, surface_fn, processed_dir=None, transform=None):
        self.surface_fn = surface_fn
        super().__init__(raw_dir, 'electrostatics', processed_dir, transform)

    def _process_item(self, pdb_file, ligand_names):
        parser = PDBParser(QUIET=True)
        model = parser.get_structure("", str(pdb_file))[0]

        protein = self.surface_fn(model)
        protein["batch"] = torch.zeros(len(protein['xyz']), dtype=int)
        protein['name'] = pdb_file.name

        protein['electrostatics'] = torch.from_numpy(
            compute_electrostatics(pdb_file, protein['xyz'])
        )

        return protein


class AffinityDataset(ProcessedPDBDataset):
    # TODO: note that I consider all proteins without sampling from clusters! (i.e. I assigned unique clusters)
    def __init__(self, raw_dir, split, surface_fn, processed_dir=None, transform=None):
        self.surface_fn = surface_fn
        self.affinities = {}
        super().__init__(raw_dir, split, processed_dir, transform)

    def create_clusters(self, raw_dir, split):
        csv_file = Path(raw_dir, f"interactions_{split}.csv")
        table = pd.read_csv(csv_file)
        table = table[['pdb', 'chain', 'affinity', 'cluster']]
        self.clusters = {}
        for pdbid, chain, affinity, cluster in tqdm(table.values):
            cluster = int(float(cluster))

            pdb_file = Path(self.pdb_dir, f"{pdbid}_{chain}.pdb")
            if not cluster in self.clusters:
                self.clusters[cluster] = defaultdict(set)
            self.clusters[cluster][pdb_file].add(pdbid)
            self.affinities[pdbid] = affinity

        self.cluster_ids = list(self.clusters.keys())

    def _process_item(self, pdb_file, ligand_names):
        parser = PDBParser(QUIET=True)
        model = parser.get_structure("", str(pdb_file))[0]

        sample = self.surface_fn(model)
        sample["batch"] = torch.zeros(len(sample['xyz']), dtype=int)
        sample['name'] = pdb_file.name

        pdbid = pdb_file.stem.split('_')[0]
        sample['affinity'] = torch.tensor([self.affinities[pdbid]])

        ligand_coords = []
        ligand_types = []
        ligand_bonds = []
        ligand_bond_types = []

        sdf_file = Path(self.sdf_dir, f"{pdbid}.sdf")
        supp = Chem.SDMolSupplier(str(sdf_file), sanitize=False)
        assert len(supp) == 1
        rdmol = supp[0]

        # Convert aromatic bonds to single and double
        # TODO: fix this – right now it's a quick hack
        Chem.Kekulize(rdmol)
        for bond in rdmol.GetBonds():
            if bond.GetBondType() == Chem.BondType.AROMATIC:
                bond.SetBondType(Chem.BondType.SINGLE)

        ligand = featurize_ligand(rdmol)
        # assert there is contact
        assert torch.any(torch.cdist(sample['atom_xyz'], ligand['xyz']) <= 5.0)

        ligand_coords.append(ligand['xyz'])
        ligand_types.append(ligand['types'])
        ligand_bonds.append(ligand['bonds'])
        ligand_bond_types.append(ligand['bond_types'])

        assert len(ligand_coords) >= 1, "no ligand found"

        idx_offset = [0]
        for coord in ligand_coords:
            idx_offset.append(idx_offset[-1] + len(coord))

        sample["ligand_xyz"] = torch.cat(ligand_coords, dim=0)
        sample["ligand_types"] = torch.cat(ligand_types, dim=0)
        sample["ligand_bonds"] = torch.cat([x + idx_offset[i] for i, x in enumerate(ligand_bonds)], dim=1)
        sample["ligand_bond_types"] = torch.cat(ligand_bond_types)
        sample["ligand_batch"] = torch.zeros(len(sample["ligand_xyz"]))
        sample["ligand_sizes"] = torch.tensor([len(x) for x in ligand_coords])
        sample["ligand_mask"] = torch.arange(len(ligand_coords)).repeat_interleave(sample["ligand_sizes"])

        # sanity check: bonds should only connect atoms in the same molecule
        assert torch.all(sample["ligand_mask"][sample["ligand_bonds"][0]] ==
                         sample["ligand_mask"][sample["ligand_bonds"][1]])

        return sample


if __name__ == "__main__":
    from lightning_modules import BaseModule

    surf_params = {
        'msms_bin': '/home/schneuing/bin/msms/msms.x86_64Linux2.2.6.1',
        'resolution': 1.0
    }
    pl_module = BaseModule(0, 0, 0, "", PDBDataset, "msms", surf_params)

    dataset = PDBDataset("/work/lpdi/users/ilia/FragDesign/dataset", "train",
                         pl_module.pdb_to_surface)
    print(dataset[0])
