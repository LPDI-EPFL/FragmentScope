import os
import pickle
import numpy as np

from pymol import cmd, stored
from pymol.cgo import *

COLORLIST = [
        '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6',
        '#bcf60c', '#fabebe', '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000', '#aaffc3',
        '#808000', '#ffd8b1', '#000075', '#808080', '#ffffff', '#000000'
    ]


def bwr_gradient(vals):
    """ Blue-white-red gradient """
    max = np.max(vals)
    min = np.min(vals)

    # normalize values
    vals -= (max + min) / 2
    if min >= max:
        vals *= 0
    else:
        vals *= 2 / (max - min)

    blue_vals = np.copy(vals)
    blue_vals[vals >= 0] = 0
    blue_vals = abs(blue_vals)
    red_vals = vals
    red_vals[vals < 0] = 0
    r = 1.0 - blue_vals
    g = 1.0 - (blue_vals + red_vals)
    b = 1.0 - red_vals
    return np.stack(([COLOR] * len(vals), r, g, b))


def send2pymol(xyz, vals, name, dotSize=0.3):
    num_points = len(xyz)
    spheres = np.stack([
        [SPHERE] * num_points,
        xyz[:, 0],
        xyz[:, 1],
        xyz[:, 2],
        [dotSize] * num_points,
    ])

    colors = bwr_gradient(vals)

    obj = np.empty(4 * num_points + spheres.size)
    obj[0::9] = colors[0, :]
    obj[1::9] = colors[1, :]
    obj[2::9] = colors[2, :]
    obj[3::9] = colors[3, :]
    obj[4::9] = spheres[0, :]
    obj[5::9] = spheres[1, :]
    obj[6::9] = spheres[2, :]
    obj[7::9] = spheres[3, :]
    obj[8::9] = spheres[4, :]

    cmd.load_cgo(obj, name)


def load(path_coords, path_desc, name):
    xyz = np.load(path_coords)
    vals = np.load(path_desc)
    print('LOADING', path_coords)
    print(xyz.shape)
    # rgb = hex2rgb(color)
    send2pymol(xyz, vals, name)


def hex2rgb(h):
    h = h[1:]
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def load_surfaces(path_coords, path_desc, *args, _self=cmd):
        path_coords = path_coords.strip()
        path_desc = path_desc.strip()
        name = path_coords.split('/')[-1]
        if len(args) == 1:
            name = args[0]
        load(path_coords, path_desc, name)


cmd.extend("load_surfaces", load_surfaces)
