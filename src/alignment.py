import torch
import numpy as np
import open3d as o3d

from rdkit.Chem import Mol

FLOAT = torch.float64


def rmsd_on_molecules(true_mol, true_coords, pred_mol, pred_coords):
    mapping = np.array(pred_mol.GetSubstructMatch(true_mol))
    if mapping is not None and len(mapping) > 0:
        return rmsd(true_coords, pred_coords[mapping])

    mapping = np.array(true_mol.GetSubstructMatch(pred_mol))
    if mapping is not None and len(mapping) > 0:
        return rmsd(true_coords[mapping], pred_coords)

    return None


def rmsd(true, pred):
    return np.sqrt(((true - pred) ** 2).sum(-1).mean())


def transform_vectors(t, R, vectors):
    return (R @ vectors.T).T + t


def transform_homogeneous(H, vectors):
    n = len(vectors)
    x = np.hstack([vectors, np.ones((n, 1))])
    z = (H @ x.T).T
    return (z / z[:, -1:])[:, :-1]


def transform_molecule(t, R, molecule):
    coordinates = molecule.GetConformer().GetPositions()
    coordinates = transform_vectors(t, R, coordinates)

    new_molecule = Mol(molecule)
    new_conformer = new_molecule.GetConformer()
    for i, xyz in enumerate(coordinates):
        new_conformer.SetAtomPosition(i, xyz)

    return new_molecule


def transform_homogeneous_molecule(H, molecule):
    coordinates = molecule.GetConformer().GetPositions()
    coordinates = transform_homogeneous(H, coordinates)

    new_molecule = Mol(molecule)
    new_conformer = new_molecule.GetConformer()
    for i, xyz in enumerate(coordinates):
        new_conformer.SetAtomPosition(i, xyz)

    return new_molecule


def get_6d_u_v(R):
    # R -> u, v
    return R[:, 0], R[:, 1]


def get_6d_R(u, v):
    # u, v -> R
    if isinstance(u, torch.Tensor) and isinstance(v, torch.Tensor):
        first = u / torch.norm(u)
        second = v - (first @ v) * first
        second = second / torch.norm(second)
        third = torch.cross(first, second)
        return torch.cat([
            first.view(-1, 1),
            second.view(-1, 1),
            third.view(-1, 1)
        ], dim=-1)
    else:
        first = u / np.linalg.norm(u)
        second = v - (first @ v) * first
        second = second / np.linalg.norm(second)
        third = np.cross(first, second)
        return np.concatenate([
            first.reshape((-1, 1)),
            second.reshape((-1, 1)),
            third.reshape((-1, 1)),
        ], axis=-1)


def loss_fn(fi, fj, ri, rj, ni, nj, t, u, v, similarity, sigma, beta):
    coeff = 1 / (np.sqrt(2 * np.pi * sigma ** 2))

    R = get_6d_R(u, v)
    Rrj_t = torch.einsum('nm,jm->jn', R, rj) + t  # (M, 3)
    Rrj_t_ri = Rrj_t[None, :, :] - ri[:, None, :]  # (N, M, 3)
    norm_Rrj_t_ri = torch.norm(Rrj_t_ri, p=2, dim=-1)  # (N, M)
    exp = coeff * torch.exp(-1 * norm_Rrj_t_ri / (2 * sigma ** 2))  # (N, M)

    ni_exp = torch.einsum('in,ij->jn', ni, exp)  # (M, 3)
    Rnj = torch.einsum('nm,jm->jn', R, nj)
    Rnj_ni_exp = (Rnj * ni_exp).sum(-1)  # (M, 1)
    Rnj_ni_exp = 1 - torch.sigmoid(Rnj_ni_exp)

    fi_exp = torch.einsum('ik,ij->jk', fi, exp)  # (M, E)
    if similarity == 'euclidean':
        fj_fi_exp = torch.norm(fj - fi_exp, p=2, dim=-1)  # (M, 1)
        fj_fi_exp = torch.sigmoid(fj_fi_exp)
    elif similarity == 'dot':
        fj_fi_exp = (fj * fi_exp).sum(-1)  # (M, 1)
        fj_fi_exp = 1 - torch.sigmoid(fj_fi_exp)
    elif similarity == 'cosine':
        fi_exp_normalized = fi_exp / torch.norm(fi_exp, dim=-1, p=2)[:, None]  # (M, E)
        fj_normalized = fj / torch.norm(fj, dim=-1, p=2)[:, None]  # (M, E)
        fj_fi_exp = (fj_normalized * fi_exp_normalized).sum(-1)  # (M, 1)
        fj_fi_exp = 1 - torch.sigmoid(fj_fi_exp)
    else:
        raise NotImplementedError

    loss = torch.mean(beta * fj_fi_exp + (1 - beta) * Rnj_ni_exp)
    return loss


def align_torch(ri, ni, fi, rj, nj, fj, similarity, sigma, beta, lr_t, lr_R, epochs, device):
    t = torch.zeros(3, dtype=FLOAT, device=device)
    R = torch.eye(3, dtype=FLOAT, device=device)
    u, v = get_6d_u_v(R)

    t.requires_grad = True
    u.requires_grad = True
    v.requires_grad = True

    optimizer = torch.optim.Adam([
        {'params': t, 'lr': lr_t},
        {'params': [u, v], 'lr': lr_R}
    ])

    final_loss = None
    final_t = None
    final_u = None
    final_v = None

    for epoch in range(epochs):
        loss = loss_fn(
            fi=fi, fj=fj,
            ri=ri, rj=rj,
            ni=ni, nj=nj,
            t=t, u=u, v=v,
            similarity=similarity,
            sigma=sigma,
            beta=beta,
        )
        loss.backward()

        optimizer.step()
        optimizer.zero_grad()

        if final_loss is None or loss < final_loss:
            final_loss = loss.clone()
            final_t = t.clone()
            final_u = u.clone()
            final_v = v.clone()

    return (
        final_t.detach().cpu().numpy(),
        get_6d_R(final_u, final_v).detach().cpu().numpy(),
        final_loss.detach().cpu().item()
    )


def align_ransac(ri, ni, fi, rj, nj, fj, distance_threshold, ransac_n, max_iter, max_validation, icp):
    ri_o3d = o3d.geometry.PointCloud()
    ri_o3d.points = o3d.utility.Vector3dVector(ri)
    ri_o3d.normals = o3d.utility.Vector3dVector(ni)

    fi_o3d = o3d.registration.Feature()
    fi_o3d.data = fi.T

    rj_o3d = o3d.geometry.PointCloud()
    rj_o3d.points = o3d.utility.Vector3dVector(rj)
    rj_o3d.normals = o3d.utility.Vector3dVector(nj)

    fj_o3d = o3d.registration.Feature()
    fj_o3d.data = fj.T

    r = o3d.registration.registration_ransac_based_on_feature_matching(
        rj_o3d,
        ri_o3d,
        fj_o3d,
        fi_o3d,
        distance_threshold,
        o3d.registration.TransformationEstimationPointToPoint(False),
        ransac_n,
        [
            o3d.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.registration.CorrespondenceCheckerBasedOnDistance(1.5),
            o3d.registration.CorrespondenceCheckerBasedOnNormal(np.pi / 2),
        ],
        o3d.registration.RANSACConvergenceCriteria(max_iter, max_validation)
    )
    if icp == 'none':
        return r.transformation, r.inlier_rmse

    if icp == 'point-to-point':
        r = o3d.registration.registration_icp(
            rj_o3d, ri_o3d, 1.0, r.transformation, o3d.registration.TransformationEstimationPointToPoint(),
        )
        return r.transformation, r.inlier_rmse
    if icp == 'point-to-plane':
        r = o3d.registration.registration_icp(
            rj_o3d, ri_o3d, 1.0, r.transformation, o3d.registration.TransformationEstimationPointToPlane(),
        )
        return r.transformation, r.inlier_rmse

    raise NotImplementedError


def rigid_transform_3d(source, target):
    assert source.shape == target.shape

    num_rows, num_cols = source.shape
    if num_rows != 3:
        raise Exception(f"matrix A is not 3xN, it is {num_rows}x{num_cols}")

    num_rows, num_cols = target.shape
    if num_rows != 3:
        raise Exception(f"matrix B is not 3xN, it is {num_rows}x{num_cols}")

    # find mean column wise
    centroid_A = torch.mean(source, dim=1)
    centroid_B = torch.mean(target, dim=1)

    # ensure centroids are 3x1
    centroid_A = centroid_A.view(-1, 1)
    centroid_B = centroid_B.view(-1, 1)

    # subtract mean
    Am = source - centroid_A
    Bm = target - centroid_B

    H = Am @ Bm.T

    # find rotation
    U, S, Vt = np.linalg.svd(H)
    R = torch.tensor(Vt.T @ U.T)

    # special reflection case
    if np.linalg.det(R) < 0:
        Vt[2, :] *= -1
        R = torch.tensor(Vt.T @ U.T)

    t = -R @ centroid_A + centroid_B

    return R, t