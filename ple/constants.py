protein_atom_mapping = {
    "H": 0, "C": 1, "N": 2, "O": 3, "S": 4, "Se": 5
}
ligand_atom_mapping = {
    'C': 0, 'O': 1, 'N': 2, 'P': 3, 'S': 4, 'Fe': 5, 'F': 6,
    'Cl': 7, 'Mg': 8, 'Br': 9, 'As': 10, 'I': 11, 'B': 12, 'Se': 13
}
bond_mapping = {
    "NOBOND": 0, "SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3
}

vdw_radii = {
    'N': 1.55, 'O': 1.52, 'C': 1.70, 'H': 1.10, 'S': 1.80, 'P': 1.80,
    'SE': 1.90, 'K': 2.75, 'NA': 2.27, 'MG': 1.73, 'ZN': 1.39
}  # [A], source: https://en.wikipedia.org/wiki/Van_der_Waals_radius
