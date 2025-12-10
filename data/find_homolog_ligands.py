# conda install -c schrodinger -c conda-forge pymol

# conda create -n pymol -c schrodinger -c conda-forge pymol
# conda activate pymol
# Run as: pymol -cqr find_homolog_ligands.py -- /scratch/izar/schneuing/tmp/2gz2.cif /scratch/izar/schneuing/tmp/2gz2_homolog_ligands.cif 2gz2_1[optional]

import sys
import json
import requests
from pathlib import Path

import pymol


def get_sequence(pdb_id, entity_id):
    PDB_QUERY = "https://data.rcsb.org/rest/v1/core/polymer_entity/{}/{}"

    response_pdb = requests.get(PDB_QUERY.format(pdb_id, entity_id))
    assert response_pdb.status_code == 200

    return response_pdb.json()['entity_poly']['pdbx_seq_one_letter_code']


def get_homologs(sequence, max_results=500):

    SEARCH_QUERY = "https://search.rcsb.org/rcsbsearch/v2/query?json={}"

    search_params = {
      "query": {
        "type": "terminal",
        "service": "sequence",
        "parameters": {
          "evalue_cutoff": 0.1,
          "identity_cutoff": 0.9,
          "sequence_type": "protein",
          "value": sequence
        }
      },
      "return_type": "entry",
      "request_options": {
        "paginate": {
          "start": 0,
          "rows": max_results
        },
        "results_content_type": [
          "experimental"
        ],
        "sort": [
          {
            "sort_by": "score",
            "direction": "desc"
          }
        ],
        "scoring_strategy": "combined"
      }
    }

    response_search = requests.get(SEARCH_QUERY.format(json.dumps(search_params)))
    assert response_search.status_code == 200

    results = response_search.json()
    pdbs = [x['identifier'] for x in results['result_set']]
    # n_results = results['total_count']
    # assert len(pdbs) == n_results

    return pdbs


if __name__ == "__main__":

    ref_file = sys.argv[1]
    out_file = sys.argv[2]

    pymol.cmd.load(ref_file, 'ref')
    n_residues = pymol.cmd.count_atoms("ref and name CA")

    if len(sys.argv) > 3:
        pdb_id, entity_id = sys.argv[3].split('_')
        pdb_id = pdb_id.upper()
        sequence = get_sequence(pdb_id, entity_id)
    else:
        fasta = pymol.cmd.get_fastastr('ref')
        fasta = [x.strip().replace('?', 'X') for x in fasta.split('\n')]
        fasta = [x for x in fasta if not x.startswith('>')]
        sequence = ''.join(fasta)

    homologs = get_homologs(sequence)
    print(f"Found {len(homologs)} homologs")

    aligned = []
    results = {'pdb': [], 'residues_aligned': [], 'residues_in_query': [], 'rmsd': []}
    for i, pdb in enumerate(homologs):

        pymol.cmd.set('assembly', 1)  # only load one biological unit
        pymol.cmd.load(f'https://files.rcsb.org/download/{pdb}.cif', pdb)

        rmsd_after_refinement, aligned_atoms_after_refinement, \
            refinement_cycles, rmsd_before_refinement, \
            aligned_atoms_before_refinement, raw_alignment_score, \
            residues_aligned = pymol.cmd.align(pdb, 'ref')

        print(f"[{i}/{len(homologs)-1}] {pdb}: {residues_aligned}/{n_residues} residues aligned, "
              f"RMSD={rmsd_after_refinement:.3g}A")

        aligned.append(pdb)
        results['pdb'].append(pdb)
        results['residues_aligned'].append(residues_aligned)
        results['residues_in_query'].append(n_residues)
        results['rmsd'].append(rmsd_after_refinement)

    # pymol.cmd.select('out', f"hetatm and not solvent and ({' or '.join(aligned)})")
    pymol.cmd.select('out', f"ref or (hetatm and not solvent and ({' or '.join(aligned)}))")

    # select ligands in proximity of ref
    pymol.cmd.select('out', 'byres(out) within 5 of ref')

    # remove waters
    pymol.cmd.select('water', 'out and solvent')
    pymol.cmd.remove('water')

    pymol.cmd.save(out_file, 'out')

    log_file = Path(Path(out_file).parent, f"{Path(out_file).stem}_log.csv")
    with open(log_file, 'w') as f:
        f.write(','.join(results.keys()) + '\n')
        for values in zip(*results.values()):
            values = map(str, values)
            f.write(','.join(values) + '\n')

    pymol.cmd.reinitialize()
