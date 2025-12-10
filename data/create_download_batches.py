import sys
import json

with open(sys.argv[1], 'r') as f:
    pdb_list = json.load(f)

print(f'Will process {len(pdb_list)} files')

pdb_cs_list = ','.join(pdb_list)
with open(sys.argv[2], 'w') as f:
    f.write(pdb_cs_list)
