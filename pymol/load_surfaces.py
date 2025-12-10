import os
import pickle
import numpy as np

from pymol import cmd, stored
from pymol.cgo import *

COLORLIST = [
        '#818589', '#e6194b', '#3cb44b', '#ffe119', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6',
        '#bcf60c', '#fabebe', '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000', '#aaffc3',
        '#808000', '#ffd8b1', '#000075', '#808080', '#ffffff', '#000000'
    ]


def send2pymol(xyz, name, rgb, dotSize=0.3):
    num_points = len(xyz)
    spheres = np.stack([
        [SPHERE] * num_points,
        xyz[:, 0],
        xyz[:, 1],
        xyz[:, 2],
        [dotSize] * num_points,
    ])

    colors = [COLOR] * num_points

    r_colors = [rgb[0]] * num_points
    g_colors = [rgb[1]] * num_points
    b_colors = [rgb[2]] * num_points

    obj = np.empty(4 * num_points + spheres.size)
    obj[0::9] = colors
    obj[1::9] = r_colors
    obj[2::9] = g_colors
    obj[3::9] = b_colors
    obj[4::9] = spheres[0, :]
    obj[5::9] = spheres[1, :]
    obj[6::9] = spheres[2, :]
    obj[7::9] = spheres[3, :]
    obj[8::9] = spheres[4, :]

    cmd.load_cgo(obj, name)


def load(path, name, color):
    xyz = np.load(path)
    print('LOADING', path)
    print(xyz.shape)
    rgb = hex2rgb(color)
    send2pymol(xyz, name, rgb)


def hex2rgb(h):
    h = h[1:]
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def load_surfaces(*args, _self=cmd):
    for i, path in enumerate(args):
        path = path.strip()
        name = path.split('/')[-1]
        color = COLORLIST[i]
        load(path, name, color)


cmd.extend("load_surfaces", load_surfaces)
