import numpy as np

from pymol import cmd, stored
from pymol.cgo import *

# Load the point cloud data from a file or generate it programmatically
xyz = np.load('/Users/igashov/cluster-work/fragscope/dMaSIF_search_3layer_16dims_9A_0.7res_150sup_epoch33/example/6vhw_A.coord.npy')

dotSize = 0.3
num_points = len(xyz)
print(num_points)
spheres = np.stack([
    [SPHERE] * num_points,
    xyz[:, 0],
    xyz[:, 1],
    xyz[:, 2],
    [dotSize] * num_points,
])

colors = [COLOR] * num_points
r_colors = []
g_colors = []
b_colors = []
for i in range(num_points):
    r_colors.append(255)
    g_colors.append(255)
    b_colors.append(255)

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

obj_name = 'point_cloud'
cmd.load_cgo(obj, obj_name)
