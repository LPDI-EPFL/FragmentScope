import matplotlib.pyplot as plt
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import tempfile
import wandb

from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from torch_scatter import scatter
from torch import nn
from torch.utils.data import DataLoader
from torchmetrics.functional.classification import binary_auroc
from typing import Optional

from ple import pdb_dataset
from ple.ligand_encoder.gnn import InvariantGraphEncoder
from ple.surface_encoder.model import dMaSIF
from ple.surface_encoder.geometry_processing import atoms_to_points_normals
from ple.surface_encoder import geometry_processing as gp
from ple.utils.data import prepare_pdb, default_filter, prepare_sdf, TensorDict
from ple.utils.msms import pdb_to_points_normals

from tqdm import tqdm


class BaseModule(pl.LightningModule):
    def __init__(
            self,
            lr,
            batch_size,
            num_workers,
            dataset_params,
            dataset_class,
            surface_parameterization,
            surface_params,
            surface_encoder,
            surface_encoder_params
    ):
        super(BaseModule, self).__init__()

        self.lr = lr
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.surface_parameterization = surface_parameterization
        self.surface_params = surface_params
        self.compute_faces = surface_params['faces']

        if surface_encoder == 'dmasif':
            self.surface_encoder = dMaSIF(surface_encoder_params)
        elif surface_encoder == 'gem_cnn':
            self.surface_encoder = GEMCNN(surface_encoder_params)
        else:
            raise NotImplementedError(f"Surface encoder {surface_encoder} not implemented")

        self.transform = to_pyg if surface_encoder == 'gem_cnn' else None
        self.datadir = dataset_params['datadir']
        self.DatasetClass = dataset_class
        self.dataset_params = dataset_params
        self.preprocess = dataset_params['preprocess']
        self.processed_dir = None
        if self.preprocess:
            self.processed_dir = \
                Path(self.datadir, f'processed_{dataset_class.__name__}') \
                if dataset_params['processed_dir'] is None \
                else Path(dataset_params['processed_dir'])
            self.train_file = Path(self.processed_dir, 'train.pt')
            self.val_file = Path(self.processed_dir, 'val.pt')
            self.test_file = Path(self.processed_dir, 'test.pt')
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def pdb_to_surface(self, pdb, faces=False):
        faces = self.compute_faces or faces

        # read atomic structure
        protein = prepare_pdb(pdb)

        # Compute surface point cloud
        if self.surface_parameterization == 'dmasif':
            if faces:
                raise NotImplementedError("dMaSIF surfaces do not contain faces")

            if torch.cuda.is_available():
                protein = protein.cuda()

            # protein["xyz"], protein["normals"], protein["batch"] = \
            protein["xyz"], protein["normals"], _ = \
                atoms_to_points_normals(
                    protein["atom_xyz"],
                    protein["batch_atoms"],
                    atomtypes=protein["atomtypes"],
                    resolution=self.surface_params['resolution'],
                    sup_sampling=self.surface_params['sup_sampling'],
                    distance=self.surface_params['distance'],
                )

        elif self.surface_parameterization == 'msms':
            msms_out = pdb_to_points_normals(
                pdb, self.surface_params['msms_bin'],
                self.surface_params['resolution'],
                filter=lambda a: default_filter(a.parent), return_faces=faces)

            protein["xyz"] = torch.from_numpy(msms_out[0]).float()
            protein["normals"] = torch.from_numpy(msms_out[1]).float()
            if faces:
                protein['faces'] = torch.from_numpy(msms_out[2]).float()
            # protein["batch"] = torch.zeros(len(xyz), dtype=int)

        else:
            raise NotImplementedError("Available surface parameterizations "
                                      "are: {'dmasif', 'msms'}")

        return protein

    def prepare_data(self):

        if not self.preprocess:
            return

        if issubclass(self.DatasetClass, pdb_dataset.PDBDataset):

            # create dataset instances
            self.setup('fit')
            self.setup('test')

            # perform preprocessing
            self.train_dataset.preprocess()
            self.val_dataset.preprocess()
            self.test_dataset.preprocess()

        else:
            self.processed_dir.mkdir(exist_ok=True)

            if not self.train_file.exists():
                with open(Path(self.datadir, 'lists', 'train.txt'), 'r') as f:
                    train_list = f.read().splitlines()
                print('Processing training set...')
                self.DatasetClass.prepare(
                    self.train_file, self.pdb_to_surface, self.datadir, train_list)

            if not self.val_file.exists():
                with open(Path(self.datadir, 'lists', 'val.txt'), 'r') as f:
                    val_list = f.read().splitlines()
                print('Processing validation set...')
                self.DatasetClass.prepare(
                    self.val_file, self.pdb_to_surface, self.datadir, val_list)

            if not self.test_file.exists():
                with open(Path(self.datadir, 'lists', 'test.txt'), 'r') as f:
                    test_list = f.read().splitlines()
                print('Processing test set...')
                self.DatasetClass.prepare(
                    self.test_file, self.pdb_to_surface, self.datadir, test_list)

    def setup(self, stage: Optional[str] = None):
        # stage: {fit, validate, test, predict}

        if issubclass(self.DatasetClass, pdb_dataset.PDBDataset):
            if stage == 'fit' or stage == 'train':
                self.train_dataset = self.DatasetClass(
                    self.datadir, "train", self.pdb_to_surface,
                    transform=self.transform)

            if stage == 'fit' or stage == 'validate':
                self.val_dataset = self.DatasetClass(
                    self.datadir, "valid", self.pdb_to_surface,
                    transform=self.transform)

            if stage == 'test':
                self.test_dataset = self.DatasetClass(
                    self.datadir, "test", self.pdb_to_surface,
                    transform=self.transform)

        else:
            if stage == 'fit':
                self.train_dataset = self.DatasetClass(self.train_file)
                self.val_dataset = self.DatasetClass(self.val_file)
            elif stage == 'test':
                self.test_dataset = self.DatasetClass(self.test_file)
            else:
                raise NotImplementedError

    def train_dataloader(self):
        return DataLoader(self.train_dataset, self.batch_size, shuffle=True,
                          num_workers=self.num_workers,
                          # persistent_workers=True,
                          collate_fn=self.DatasetClass.collate_fn)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, self.batch_size, shuffle=False,
                          num_workers=self.num_workers,
                          # persistent_workers=True,
                          collate_fn=self.DatasetClass.collate_fn)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, self.batch_size, shuffle=False,
                          num_workers=self.num_workers,
                          # persistent_workers=True,
                          collate_fn=self.DatasetClass.collate_fn)


class dMasifSite(BaseModule):
    def __init__(
            self,
            surface_encoder,
            surface_encoder_params,
            lr,
            batch_size,
            num_workers,
            dataset_params,
            surface_parameterization,
            surface_params,
    ):
        super(dMasifSite, self).__init__(
            lr, batch_size, num_workers, dataset_params, pdb_dataset.SiteDataset,
            surface_parameterization, surface_params, surface_encoder,
            surface_encoder_params)
        self.save_hyperparameters()

        # Post-processing:
        E = surface_encoder_params['emb_dims']
        H = surface_encoder_params['post_units']
        self.net_out = nn.Sequential(
            nn.Linear(E, H),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(H, H),
            nn.LeakyReLU(negative_slope=0.2),
            nn.Linear(H, 1),
        )

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr,
                                amsgrad=True, weight_decay=1e-12)

    def forward(self, protein):
        surface_embeddings = self.surface_encoder(protein)
        return self.net_out(surface_embeddings)

    def predict(self, protein):
        return torch.sigmoid(self.forward(protein))

    def training_step(self, batch):

        iface_labels = batch['pocket']
        iface_preds = self.forward(batch)

        # balance labels
        pos_preds = iface_preds[iface_labels == 1]
        pos_labels = iface_labels[iface_labels == 1]
        neg_preds = iface_preds[iface_labels == 0]
        neg_labels = iface_labels[iface_labels == 0]

        pos_indices = torch.randperm(len(pos_labels))[:len(pos_labels)]
        neg_indices = torch.randperm(len(neg_labels))[:len(pos_labels)]

        preds = torch.cat([pos_preds[pos_indices], neg_preds[neg_indices]])
        labels = torch.cat([pos_labels[pos_indices], neg_labels[neg_indices]])

        # compute loss
        loss = F.binary_cross_entropy_with_logits(preds, labels[:, None].float())

        batch_size = batch['batch'][-1] + 1
        self.log('loss/train', loss, batch_size=batch_size)

        return {
            'loss': loss,
            'preds': preds,
            'labels': labels
        }

    def _shared_eval(self, batch, prefix, *args):
        labels = batch['pocket']
        preds = self.forward(batch)

        loss = F.binary_cross_entropy_with_logits(preds, labels[:, None].float())

        batch_size = batch['batch'][-1] + 1
        self.log(f'loss/{prefix}', loss, batch_size=batch_size, sync_dist=True)

        return {
            'loss': loss,
            'preds': preds,
            'labels': labels
        }

    def validation_step(self, batch, *args):
        return self._shared_eval(batch, 'val', *args)

    def test_step(self, batch, *args):
        return self._shared_eval(batch, 'test', *args)

    def compute_metrics(self, step_outputs, prefix):

        if len(step_outputs) < 1:
            return

        # aggregate preds and labels
        preds = torch.cat([x['preds'] for x in step_outputs]).squeeze()
        labels = torch.cat([x['labels'] for x in step_outputs])

        roc_auc = binary_auroc(preds, labels)
        self.log(f'roc_auc/{prefix}', roc_auc, prog_bar=True)

    def training_epoch_end(self, training_step_outputs):
        self.compute_metrics(training_step_outputs, 'train')

    def validation_epoch_end(self, validation_step_outputs):
        self.compute_metrics(validation_step_outputs, 'val')

    def test_epoch_end(self, test_step_outputs):
        self.compute_metrics(test_step_outputs, 'test')


class dMasifSearch(BaseModule):
    def __init__(
            self,
            surface_encoder,
            surface_encoder_params,
            ligand_encoder,
            ligand_encoder_params,
            lr,
            batch_size,
            num_workers,
            dataset_params,
            surface_parameterization,
            surface_params,
            loss_params,
    ):
        super(dMasifSearch, self).__init__(
            lr, batch_size, num_workers, dataset_params, pdb_dataset.SearchDataset,
            surface_parameterization, surface_params, surface_encoder, surface_encoder_params)
        self.save_hyperparameters()

        self.electrostatics_datadir = dataset_params['electrostatics_datadir'] \
            if 'electrostatics_datadir' in dataset_params else None

        self.affinity_datadir = dataset_params['affinity_datadir'] \
            if 'affinity_datadir' in dataset_params else None

        assert surface_encoder_params['emb_dims'] == ligand_encoder_params['output_node_nf'], \
            'Embedding dims must match'

        if ligand_encoder == 'gnn':
            self.ligand_encoder = InvariantGraphEncoder(**ligand_encoder_params)
        # elif ligand_encoder == 'transformer':
        #     self.ligand_encoder = LigandGraphTransformer(**ligand_encoder_params)
        else:
            raise NotImplementedError(f"{ligand_encoder} ligand encoder not available")

        self.loss_type = loss_params.get('loss_type', 'dot')
        self.regularization = loss_params['regularize_desc']
        self.negatives = loss_params['negatives']
        self.thresh = float(loss_params['thresh'])
        assert sum(self.negatives.values()) == 1.0
        assert self.loss_type in ['dot', 'cos', 'l2']

        self.curvatures_boosting = None
        self.electrostatics_loader = None
        self.affinity_loader = None

    def compute_curvature_separator(self, n_complexes):
        all_curvatures = []
        all_labels = []
        examples_cnt = 0

        for batch in tqdm(self.train_dataloader(), total=n_complexes // self.batch_size):
            if examples_cnt >= n_complexes:
                break

            batch = TensorDict(**batch).to(self.device)
            curv_features = gp.curvatures(
                batch["xyz"],
                triangles=None,
                normals=batch["normals"],
                scales=self.surface_encoder.curvature_scales,
                batch=batch["batch"],
            )
            surf_xyz, ligand_xyz = batch['xyz'], batch['ligand_xyz']
            surf_batch, ligand_batch = batch['batch'], batch['ligand_batch']
            dists = torch.cdist(surf_xyz, ligand_xyz.float())
            dists = dists + self.thresh * (surf_batch[:, None] != ligand_batch[None, :])

            # Positive and negative examples
            pos_idx = torch.where(dists.min(1).values < self.thresh)[0]
            neg_idx = torch.where(dists.min(1).values >= self.thresh)[0]
            neg_idx = neg_idx[torch.randperm(len(neg_idx))[:len(pos_idx)]]
            assert pos_idx.shape == neg_idx.shape

            curvatures = torch.cat([curv_features[pos_idx], curv_features[neg_idx]])
            labels = torch.cat([torch.ones_like(pos_idx), torch.zeros_like(neg_idx)])
            assert curvatures[..., 0].shape == labels.shape

            all_curvatures.append(curvatures)
            all_labels.append(labels)
            examples_cnt += len(batch["batch"].unique())

        all_curvatures = torch.cat(all_curvatures, dim=0)
        all_labels = torch.cat(all_labels, dim=0).squeeze()

        self.curvatures_boosting = HistGradientBoostingClassifier()
        self.curvatures_boosting.fit(all_curvatures.detach().cpu().numpy(), all_labels.detach().cpu().numpy())
        pred_labels = self.curvatures_boosting.predict_proba(all_curvatures.detach().cpu().numpy())[:, 1]
        pred_labels = torch.tensor(pred_labels, device=self.device)
        roc_auc = binary_auroc(pred_labels, all_labels).detach().item()

        print(f'Prepared GB pocket classifier based on curvature features: ROC-AUC={roc_auc:.3f}')
        print(f'Used {examples_cnt} protein examples')

    def is_concave_like_pocket(self, _curvatures):
        predictions = self.curvatures_boosting.predict(_curvatures.detach().cpu().numpy())
        return torch.tensor(predictions, device=_curvatures.device, dtype=torch.bool)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr, amsgrad=True, weight_decay=1e-12)

    def setup(self, stage: Optional[str] = None, n_separator_complexes: int = 750):

        super().setup(stage)

        if stage == 'fit' or stage == 'validate':

            self.compute_curvature_separator(n_complexes=n_separator_complexes)
            if self.electrostatics_datadir is not None:
                electrostatics_dataset = pdb_dataset.ElectrostaticsDataset(
                    self.electrostatics_datadir, self.pdb_to_surface,
                    transform=self.transform)
                self.electrostatics_loader = DataLoader(
                    electrostatics_dataset, self.batch_size, shuffle=False,
                    collate_fn=self.DatasetClass.collate_fn)

            if self.affinity_datadir is not None:
                affinity_dataset = pdb_dataset.AffinityDataset(
                    self.affinity_datadir, 'affinity', self.pdb_to_surface,
                    transform=self.transform)
                self.affinity_loader = DataLoader(
                    affinity_dataset, self.batch_size, shuffle=False,
                    collate_fn=self.DatasetClass.collate_fn)

    def forward(self, sample):
        # with torch.autocast(device_type='cuda', dtype=torch.float16):  # mixed precision
        surface_embeddings, surface_curvatures = self.surface_encoder(sample)
        ligand_embeddings = self.ligand_encoder(
            sample["ligand_xyz"], sample["ligand_types"], sample["ligand_mask"],
            sample["ligand_bonds"], sample["ligand_bond_types"])
        return surface_embeddings, surface_curvatures, ligand_embeddings

    @torch.no_grad()
    def encode_protein(self, pdb_file, faces=False):
        protein = self.pdb_to_surface(pdb_file, faces=faces)
        protein["batch"] = torch.zeros(len(protein['xyz']), dtype=int)
        protein['name'] = pdb_file.name
        protein = protein.to(self.device)
        protein['desc'], _ = self.surface_encoder(protein)
        return protein

    @torch.no_grad()
    def encode_ligand(self, sdf_file):
        ligand = prepare_sdf(sdf_file)
        ligand["batch"] = torch.zeros(len(ligand['xyz']), dtype=int)
        ligand['name'] = sdf_file.name
        ligand = ligand.to(self.device)
        ligand['desc'] = self.ligand_encoder(
            ligand["xyz"], ligand["types"], ligand["batch"],
            ligand["bonds"], ligand["bond_types"])
        return ligand

    def sample_examples(self, surf_xyz, surf_batch, surf_curv, ligand_xyz, ligand_batch, negatives):
        dists = torch.cdist(surf_xyz, ligand_xyz.float())
        dists = dists + self.thresh * (surf_batch[:, None] != ligand_batch[None, :])

        # Positives
        positive_surf_idx, positive_ligand_idx = torch.where(dists < self.thresh)
        positive_labels = torch.ones_like(positive_surf_idx)

        # Negatives
        negative_surf_idx, negative_ligand_idx = [], []
        for category, percentage in negatives.items():
            n_negatives_per_category = int(percentage * len(positive_surf_idx))
            if category == 'pockets':
                neg_surf_idx = positive_surf_idx[torch.randperm(len(positive_surf_idx))]
                neg_surf_idx = neg_surf_idx[:n_negatives_per_category]
            elif category == 'rest_concave':
                neg_surf_idx = torch.where(
                    (dists.min(1).values >= self.thresh) & self.is_concave_like_pocket(surf_curv).squeeze()
                )[0]
                if len(neg_surf_idx) > n_negatives_per_category:
                    neg_surf_idx = neg_surf_idx[torch.randint(len(neg_surf_idx), (n_negatives_per_category,))]
            elif category == 'rest_convex':
                neg_surf_idx = torch.where(
                    (dists.min(1).values >= self.thresh) & ~self.is_concave_like_pocket(surf_curv).squeeze()
                )[0]
                if len(neg_surf_idx) > n_negatives_per_category:
                    neg_surf_idx = neg_surf_idx[torch.randint(len(neg_surf_idx), (n_negatives_per_category,))]
            else:
                raise NotImplementedError(category)

            neg_ligand_idx = torch.randint(len(ligand_xyz), (len(neg_surf_idx),), device=dists.device)
            negative_surf_idx.append(neg_surf_idx)
            negative_ligand_idx.append(neg_ligand_idx)

        negative_surf_idx = torch.cat(negative_surf_idx, dim=0)
        negative_ligand_idx = torch.cat(negative_ligand_idx, dim=0)
        negative_labels = torch.zeros_like(negative_surf_idx)

        surface_idx = torch.cat([positive_surf_idx, negative_surf_idx])
        ligand_idx = torch.cat([positive_ligand_idx, negative_ligand_idx])
        labels = torch.cat([positive_labels, negative_labels])

        return surface_idx, ligand_idx, labels

    def compute_loss(self, surf_xyz, surf_embedding, surf_curv, surf_batch,
                     ligand_xyz, ligand_embedding, ligand_batch, negatives):

        surface_idx, ligand_idx, labels = self.sample_examples(
            surf_xyz=surf_xyz,
            surf_batch=surf_batch,
            surf_curv=surf_curv,
            ligand_xyz=ligand_xyz,
            ligand_batch=ligand_batch,
            negatives=negatives,
        )
        surf_embedding = surf_embedding[surface_idx]
        ligand_embedding = ligand_embedding[ligand_idx]

        if self.loss_type == 'dot':
            predictions = torch.sum(surf_embedding * ligand_embedding, dim=1)
        elif self.loss_type == 'cos':
            predictions = torch.sum(surf_embedding * ligand_embedding, dim=1)
            predictions = predictions / (surf_embedding ** 2).sum(dim=1).sqrt()
            predictions = predictions / (ligand_embedding ** 2).sum(dim=1).sqrt()
        elif self.loss_type == 'l2':
            predictions = ((surf_embedding - ligand_embedding) ** 2).sum(dim=1).sqrt()
        else:
            raise NotImplementedError

        loss = F.binary_cross_entropy_with_logits(predictions, labels.float())
        contrastive_loss = loss.detach()

        if self.regularization > 0.0:
            l2_reg = (surf_embedding**2).sum() + (ligand_embedding**2).sum()
            l2_reg = l2_reg / (len(surf_embedding) + len(ligand_embedding))
            loss = loss + self.regularization * l2_reg

        return loss, predictions, labels, contrastive_loss

    def training_step(self, batch):

        try:
            surf_emb, surf_curv, ligand_emb = self.forward(batch)

            if torch.any(torch.isnan(surf_emb)):
                print("Found NaN in surface embedding. Skipping batch...")
                return None

            if torch.any(torch.isnan(ligand_emb)):
                print("Found NaN in ligand embedding. Skipping batch...")
                return None

            self.log('norm_surf_desc/train',
                     torch.linalg.norm(surf_emb, dim=1).mean(),
                     batch_size=len(surf_emb), prog_bar=False)
            self.log('norm_lig_desc/train',
                     torch.linalg.norm(ligand_emb, dim=1).mean(),
                     batch_size=len(ligand_emb), prog_bar=False)

            loss, preds, labels, contrastive_loss = self.compute_loss(
                surf_xyz=batch['xyz'],
                surf_embedding=surf_emb,
                surf_curv=surf_curv,
                surf_batch=batch['batch'],
                ligand_xyz=batch['ligand_xyz'],
                ligand_embedding=ligand_emb,
                ligand_batch=batch['ligand_batch'],
                negatives=self.negatives,
            )

        except RuntimeError as e:
            # this is not supported for multi-GPU
            if self.trainer.num_devices < 2 and 'out of memory' in str(e):
                print('WARNING: ran out of memory, skipping to the next batch')
                return None
            else:
                raise e

        if torch.isnan(loss):
            print("Loss is NaN. Skipping batch...")
            return None

        # Logging
        batch_size = len(preds)
        self.log('loss/train', loss, batch_size=batch_size)
        roc_auc = binary_auroc(preds, labels)
        self.log('roc_auc/train', roc_auc, batch_size=batch_size, prog_bar=True)
        self.log('contrastive_loss/train', contrastive_loss,
                 batch_size=batch_size, prog_bar=True)
        self.log('pos_desc_dp/train', preds[labels == 1].mean(),
                 batch_size=torch.sum(labels == 1), prog_bar=False)
        self.log('neg_desc_dp/train', preds[labels == 0].mean(),
                 batch_size=torch.sum(labels == 0), prog_bar=False)

        return {
            'loss': loss,
            'preds': preds,
            'labels': labels
        }

    def _shared_eval(self, batch, prefix, *args):
        strategies = [
            {'pockets': 1.0},
            {'rest_concave': 1.0},
            {'rest_convex': 1.0},
            {'pockets': 0.5, 'rest_concave': 0.5},
            {'pockets': 0.5, 'rest_convex': 0.5},
            {'rest_concave': 0.5, 'rest_convex': 0.5},
            {'pockets': 0.33, 'rest_concave': 0.33, 'rest_convex': 0.33},
        ]
        surf_emb, surf_curv, ligand_emb = self.forward(batch)

        for negatives in strategies:
            loss, preds, labels, contrastive_loss = self.compute_loss(
                surf_xyz=batch['xyz'],
                surf_embedding=surf_emb,
                surf_curv=surf_curv,
                surf_batch=batch['batch'],
                ligand_xyz=batch['ligand_xyz'],
                ligand_embedding=ligand_emb,
                ligand_batch=batch['ligand_batch'],
                negatives=negatives,
            )
            roc_auc = binary_auroc(preds, labels)
            suffix = '+'.join(negatives.keys())
            batch_size = len(preds)
            self.log(f'loss_{suffix}/{prefix}', loss, batch_size=batch_size)
            self.log(f'contrastive_loss_{suffix}/{prefix}', contrastive_loss, batch_size=batch_size)
            self.log(f'roc_auc_{suffix}/{prefix}', roc_auc, batch_size=batch_size)

        loss, preds, labels, contrastive_loss = self.compute_loss(
            surf_xyz=batch['xyz'],
            surf_embedding=surf_emb,
            surf_curv=surf_curv,
            surf_batch=batch['batch'],
            ligand_xyz=batch['ligand_xyz'],
            ligand_embedding=ligand_emb,
            ligand_batch=batch['ligand_batch'],
            negatives=self.negatives,
        )
        batch_size = len(preds)
        self.log(f'loss/{prefix}', loss, batch_size=batch_size, sync_dist=True)

        return {
            'loss': loss,
            'preds': preds.detach(),
            'labels': labels.detach(),
        }

    def validation_step(self, batch, *args):
        return self._shared_eval(batch, 'val', *args)

    def test_step(self, batch, *args):
        return self._shared_eval(batch, 'test', *args)

    def compute_metrics(self, step_outputs, prefix):

        if len(step_outputs) < 1:
            return

        # aggregate preds and labels
        preds = torch.cat([x['preds'] for x in step_outputs]).squeeze()
        labels = torch.cat([x['labels'] for x in step_outputs])

        roc_auc = binary_auroc(preds, labels)
        self.log(f'roc_auc/{prefix}', roc_auc, prog_bar=True)

    @torch.no_grad()
    def compute_electrostatics_correlation(self):

        self.eval()
        all_embeddings = []
        all_labels = []
        for batch in self.electrostatics_loader:
            batch = TensorDict(**batch).to(self.device)
            embeddings, _ = self.surface_encoder(batch)

            all_embeddings.append(embeddings)
            all_labels.append(batch['electrostatics'])

        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_labels = torch.cat(all_labels, dim=0).unsqueeze(-1)

        # Compute least squares
        W = torch.linalg.lstsq(all_embeddings, all_labels.float()).solution
        pred_labels = (all_embeddings @ W)
        mse_loss = F.mse_loss(pred_labels, all_labels).detach().item()
        mae_loss = F.l1_loss(pred_labels, all_labels).detach().item()
        pearson_corr = torch.corrcoef(torch.cat([pred_labels.T, all_labels.T]))[0, 1].detach().item()

        self.log(f'electrostatics_MSE', mse_loss, prog_bar=True)
        self.log(f'electrostatics_MAE', mae_loss, prog_bar=True)
        self.log(f'electrostatics_pearson', pearson_corr, prog_bar=True)

    @torch.no_grad()
    def compute_affinity_correlation(self, prefix):
        self.eval()
        all_embeddings = []
        all_labels = []
        all_batch_idx = []
        curr_batch_offset = 0
        for batch in self.affinity_loader:
            batch = TensorDict(**batch).to(self.device)
            embeddings, _ = self.surface_encoder(batch)
            ligand_embeddings = self.ligand_encoder(
                batch["ligand_xyz"], batch["ligand_types"], batch["ligand_mask"],
                batch["ligand_bonds"], batch["ligand_bond_types"]
            )

            surf_xyz, ligand_xyz = batch['xyz'], batch['ligand_xyz']
            surf_batch, ligand_batch = batch['batch'], batch['ligand_batch']
            dists = torch.cdist(ligand_xyz, surf_xyz)

            dists = dists + 100 * (ligand_batch[:, None] != surf_batch[None, :])
            surf_indices = dists.argmin(dim=1).squeeze()
            assert len(surf_indices) == len(ligand_embeddings)

            surf_embeddings = embeddings[surf_indices]
            all_embeddings.append(torch.cat([surf_embeddings, ligand_embeddings], dim=1))
            all_labels.append(batch['affinity'])

            ligand_batch_with_offset = ligand_batch + curr_batch_offset
            curr_batch_offset = max(ligand_batch_with_offset).item() + 1
            all_batch_idx.append(ligand_batch_with_offset)

            if curr_batch_offset > 100:
                break

        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_labels = torch.cat(all_labels, dim=0).unsqueeze(-1)
        all_batch_idx = torch.cat(all_batch_idx, dim=0)

        # Linear model
        W = torch.linalg.lstsq(all_embeddings, all_labels[all_batch_idx].float()).solution
        pred_labels = (all_embeddings @ W)

        # Compute metrics for each prediction
        mse_loss = F.mse_loss(pred_labels, all_labels[all_batch_idx]).detach().item()
        mae_loss = F.l1_loss(pred_labels, all_labels[all_batch_idx]).detach().item()
        pearson_corr = torch.corrcoef(torch.cat([pred_labels.T, all_labels[all_batch_idx].T]))[0, 1].detach().item()
        self.log(f'affinity_pairs_MSE/{prefix}', mse_loss, prog_bar=True)
        self.log(f'affinity_pairs_MAE/{prefix}', mae_loss, prog_bar=True)
        self.log(f'affinity_pairs_pearson/{prefix}', pearson_corr, prog_bar=True)

        # Compute metrics for aggregated values
        agg_pred_labels = scatter(pred_labels, all_batch_idx.long(), reduce='mean', dim=0)
        mse_loss = F.mse_loss(agg_pred_labels, all_labels).detach().item()
        mae_loss = F.l1_loss(agg_pred_labels, all_labels).detach().item()
        pearson_corr = torch.corrcoef(torch.cat([agg_pred_labels.T, all_labels.T]))[0, 1].detach().item()
        self.log(f'affinity_agg_MSE/{prefix}', mse_loss, prog_bar=True)
        self.log(f'affinity_agg_MAE/{prefix}', mae_loss, prog_bar=True)
        self.log(f'affinity_agg_pearson/{prefix}', pearson_corr, prog_bar=True)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir, f'affinity_prediction_plot.png')
            pred_labels_np = agg_pred_labels.squeeze().detach().cpu().numpy()
            all_labels_np = all_labels.squeeze().detach().cpu().numpy()

            plt.plot()
            plt.scatter(all_labels_np, pred_labels_np, alpha=0.3, color='royalblue')
            plt.plot([min(all_labels_np), max(all_labels_np)], [min(all_labels_np), max(all_labels_np)], color='red')
            plt.title(
                f'Affinity Prediction: [epoch={self.current_epoch}]\n'
                f'n_complexes={curr_batch_offset}, R={pearson_corr:.3f}'
            )
            plt.xlabel('Affinity')
            plt.ylabel('Predictions')
            plt.tight_layout()
            plt.savefig(tmp_path)
            plt.close()

            wandb.log({f'affinity_agg_PLOT/{prefix}': wandb.Image(str(tmp_path))}, commit=True)

    def training_epoch_end(self, training_step_outputs):
        self.compute_metrics(training_step_outputs, 'train')

    def validation_epoch_end(self, validation_step_outputs):
        self.compute_metrics(validation_step_outputs, 'val')
        self.compute_pocket_correlation(prefix='val')
        if self.electrostatics_loader is not None:
            self.compute_electrostatics_correlation()
        if self.affinity_loader is not None:
            self.compute_affinity_correlation(prefix='val')

    def test_epoch_end(self, test_step_outputs):
        self.compute_metrics(test_step_outputs, 'test')
        self.compute_pocket_correlation(prefix='test')

    def compute_pocket_correlation(self, prefix, thresh=3.0):
        all_embeddings = []
        all_labels = []
        examples_cnt = 0
        for batch in self.val_dataloader():
            batch = TensorDict(**batch).to(self.device)
            embeddings, curv_features = self.surface_encoder(batch)
            if self.current_epoch == 0:
                embeddings = curv_features

            surf_xyz, ligand_xyz = batch['xyz'], batch['ligand_xyz']
            surf_batch, ligand_batch = batch['batch'], batch['ligand_batch']
            dists = torch.cdist(surf_xyz, ligand_xyz.float())
            dists = dists + thresh * (surf_batch[:, None] != ligand_batch[None, :])

            # Positive examples that are concave like pockets
            pos_idx = torch.where(
                (dists.min(1).values < thresh) & ~self.is_concave_like_pocket(curv_features).squeeze()
            )[0]

            # Negative examples that are concave like pockets
            neg_idx = torch.where(
                (dists.min(1).values >= thresh) & ~self.is_concave_like_pocket(curv_features).squeeze()
            )[0]
            neg_idx = neg_idx[torch.randperm(len(neg_idx))[:len(pos_idx)]]
            assert pos_idx.shape == neg_idx.shape

            embeddings = torch.cat([embeddings[pos_idx], embeddings[neg_idx]])
            labels = torch.cat([torch.ones_like(pos_idx), torch.zeros_like(neg_idx)])
            assert embeddings[..., 0].shape == labels.shape

            all_embeddings.append(embeddings)
            all_labels.append(labels)
            examples_cnt += len(batch["batch"].unique())

            if examples_cnt > 100:
                break

        all_embeddings = torch.cat(all_embeddings, dim=0)
        all_labels = torch.cat(all_labels, dim=0).unsqueeze(-1)

        # dc = {
        #     'curvatures': all_embeddings.detach().cpu().numpy(),
        #     'labels': all_labels.detach().cpu().numpy(),
        # }
        # import pickle
        # pickle.dump(dc, open('/home/igashov/curv5.pkl', 'wb'))
        # set_trace()

        # Compute least squares
        W = torch.linalg.lstsq(all_embeddings, all_labels.float()).solution
        pred_labels = (all_embeddings @ W)
        mse_loss = F.mse_loss(pred_labels, all_labels).detach().item()
        mae_loss = F.l1_loss(pred_labels, all_labels).detach().item()
        bce_loss = F.binary_cross_entropy_with_logits(pred_labels, all_labels.float()).detach().item()
        roc_auc = binary_auroc(pred_labels, all_labels).detach().item()

        self.log(f'pocket_MSE/{prefix}', mse_loss, prog_bar=True)
        self.log(f'pocket_MAE/{prefix}', mae_loss, prog_bar=True)
        self.log(f'pocket_BCE/{prefix}', bce_loss, prog_bar=True)
        self.log(f'pocket_ROC_AUC/{prefix}', roc_auc, prog_bar=True)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir, f'pocket_detection_plot.png')
            pred_labels_np = pred_labels.squeeze().detach().cpu().numpy()
            all_labels_np = all_labels.squeeze().detach().cpu().numpy()

            plt.plot()
            plt.hist(pred_labels_np[all_labels_np == 1], bins=100, color='green', alpha=0.3, label='pocket')
            plt.hist(pred_labels_np[all_labels_np == 0], bins=100, color='red', alpha=0.3, label='no pocket')
            plt.title(
                f'Pocket Detection: Least Squares [epoch={self.current_epoch}]\n'
                f'n_proteins={examples_cnt}, ROC-AUC={roc_auc:.3f}'
            )
            plt.xlabel('Curvatures Projection' if self.current_epoch == 0 else 'Embeddings Projection')
            plt.legend()
            plt.tight_layout()
            plt.savefig(tmp_path)
            plt.close()

            wandb.log({f'pocket_HIST/{prefix}': wandb.Image(str(tmp_path))}, commit=True)
