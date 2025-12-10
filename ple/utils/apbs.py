import subprocess
import tempfile
import numpy as np


from pathlib import Path

# pdb2pqr_bin = '/home/gainza/lpdi_fs/programs/apbs/pdb2pqr-linux-bin64-2.1.1/pdb2pqr'
# apbs_bin = '/home/gainza/lpdi_fs/programs/apbs/APBS-1.5-linux64/bin/apbs'
# multivalue_bin = '/home/gainza/lpdi_fs/programs/apbs/APBS-1.5-linux64/share/apbs/tools/bin/multivalue'

# after the Izar software stack upgrade
apbs_bin = '/work/upcorreia/bin/apbs-pdb2pqr/bin/apbs'
multivalue_bin = '/work/upcorreia/bin/apbs-pdb2pqr/tools/bin/multivalue'
pdb2pqr_bin = '/work/upcorreia/bin/apbs-pdb2pqr/pdb2pqr/pdb2pqr.py'


def write_coord_csv(vertices, filename):
    with open(filename, 'w') as f:
        for vert in vertices:
            f.write("{},{},{}\n".format(vert[0], vert[1], vert[2]))


def compute_electrostatics(pdb_file, surf_coords):

    pdb_file = Path(pdb_file).absolute()
    basename = pdb_file.stem

    with tempfile.TemporaryDirectory() as tmpdirname:
        # tmpdirname = '/scratch/izar/schneuing/dmasif-ligand/apbs_test/tmp/'  # debug

        tmp_stem = Path(tmpdirname, basename)
        pqr_file = tmp_stem.with_suffix('.pqr')
        apbs_in_file = tmp_stem.with_suffix('.in')
        apbs_out_file = Path(tmpdirname, pqr_file.name + '.dx')
        vert_file = tmp_stem.with_suffix('.csv')
        charge_file = Path(tmpdirname, basename + '_charges.csv')

        # Run pdb2pqr
        out1 = subprocess.run(
            f"{pdb2pqr_bin} --ff=parse --whitespace --noopt --apbs-input {pdb_file} {pqr_file}",
            shell=True, capture_output=True, cwd=tmpdirname
        )
        print(out1.stderr.decode('utf-8'))

        # Run APBS
        out2 = subprocess.run(
            f"{apbs_bin} {apbs_in_file}",
            shell=True, capture_output=True, cwd=tmpdirname
        )
        print(out2.stderr.decode('utf-8'))

        # Prepare multivalue input
        write_coord_csv(surf_coords, vert_file)

        # Run multivalue
        out3 = subprocess.run(
            f"{multivalue_bin} {vert_file} {apbs_out_file} {charge_file}",
            shell=True, capture_output=True, cwd=tmpdirname
        )
        print(out3.stderr.decode('utf-8'))

        # Read the results
        charges = np.zeros(len(surf_coords))
        with open(charge_file, 'r') as f:
            for ix, line in enumerate(f.readlines()):
                charges[ix] = float(line.split(",")[3])

    # Path('io.mc').unlink()

    return charges


if __name__ == "__main__":

    # NOTE: run this before using the binaries
    # export LD_LIBRARY_PATH=/home/gainza/lpdi_fs/programs/apbs/APBS-1.5-linux64/lib/:$LD_LIBRARY_PATH

    from time import time

    point_cloud = np.load('6t2t_out.npy', allow_pickle=True).item()

    tic = time()
    charges = compute_electrostatics('6t2t.pdb', point_cloud['xyz'])
    print(f"APBS took {time() - tic} seconds")

    point_cloud['features'] = {
        'electrostatics': charges
    }

    np.save(f"6t2t_apbs_out.npy", point_cloud)
