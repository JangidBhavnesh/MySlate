
import sys
import os
import json
from pyscf import gto, df
from pyscf.data import elements

'''
Objective: Convert PySCF basis sets to BAGEL JSON format for a single atom.
'''

def l_to_angular(l):
    '''
    l -> angular momentum mapping
    '''
    labels = ['s', 'p', 'd', 'f', 'g', 'h', 'i', 'k']
    try: return labels[l]
    except IndexError: raise ValueError(f"Angular momentum l={l} not supported")

def pyscf_shell_to_bagel_shell(shell):
    '''
    PySCF shell to Bagel shell conversion
    In PySCF, a shell is represented as:
        shell = [ l,
                    [exp1, c11, c12, ...],
                    [exp2, c21, c22, ...],
                    ...
                    ]
    In BAGEL, a shell is represented as:
        {
            "angular": "s"/"p"/...,
            "prim": [exp1, exp2, ...],
            "cont": [
                        [c11, c21, ...],
                        [c12, c22, ...],
                        ...
                    ]
        }
    '''

    l = shell[0]
    primitives = shell[1:]

    if not primitives or not isinstance(primitives, (list, tuple)):
        raise ValueError(f"Unexpected shell format (no primitives): {shell}")

    assert isinstance(primitives[0], (list, tuple))

    prim_exps = [row[0] for row in primitives]

    coeff_rows = [row[1:] for row in primitives]
    ncon = len(coeff_rows[0])
    
    # Check
    for row in coeff_rows:
        assert len(row) == ncon, "Inconsistent number of contractions in shell"

    cont = [list(col) for col in zip(*coeff_rows)]

    basis_dict = {
        "angular": l_to_angular(l),
        "prim": prim_exps,
        "cont": cont,
    }
    return basis_dict

def build_basis_for_element(element, basis_spec):
    '''
    Fetch basis shells for an element from PySCF basis specification.
    '''
    z = elements.charge(element)
    mol = gto.M(atom=f"{element} 0.0 0.0 0.0",
                basis=basis_spec,
                spin=z%2, # dummy spin to avoid warnings
                verbose=0)
    assert element in mol._basis, f"Element {element} not found in mol._basis. Basis spec was: {basis_spec}"
    return mol._basis[element]

def build_auxbasis_for_element(element, orb_basis, aux_method='autoaux'):
    '''
    Build auxiliary basis for an element given an orbital basis and auxiliary method.
    Currently, I have decided to use 
    1. AutoAux algorithms proposed by Stoychev (JCTC, 13, 554, 2017)
    2. Even-tempered basis of PySCF (df.aug_etb)
    '''
    z = elements.charge(element)
    mol = gto.M(
        atom=f"{element} 0.0 0.0 0.0",
        basis={element: orb_basis},
        spin=z%2, # dummy spin to avoid warnings
        verbose=0)

    if aux_method == 'autoaux':
        aux_spec = df.autoaux(mol) 
    elif aux_method == 'aug_etb':
        aux_spec = df.aug_etb(mol)
    else:
        raise ValueError(f"Unknown aux_method: {aux_method}")
    auxmol = df.addons.make_auxmol(mol, auxbasis=aux_spec)

    aux_dict = auxmol._basis
    
    assert element in aux_dict, f"Element {element} not found in auxmol._basis. Basis spec was: {aux_spec}"
    
    return aux_dict[element]

if __name__ == "__main__":
    """
    Example usage:
    python pyscfallebagel.py U dyall.v3z > U_dyall.v3z.bagel.json
    """
    element = sys.argv[1]
    basis_spec = sys.argv[2]
    output_file = f"{element.lower()}_{basis_spec.replace('.', '_')}.bagel.json"
    

    shells = build_basis_for_element(element, basis_spec)
    bagel_shells = [pyscf_shell_to_bagel_shell(sh) for sh in shells]
    bagel_basis = {element: bagel_shells}
    with open(output_file, 'w') as f:
        json.dump(bagel_basis, f, indent=2)
    print(f"Wrote BAGEL basis to {output_file}")

    aux_method = sys.argv[3]
    if aux_method:
        auxoutput_file = f"{element.lower()}_{basis_spec.replace('.', '_')}_aux.bagel.json"
        aux_shells = build_auxbasis_for_element(element, basis_spec, aux_method=aux_method)
        aux_bagel_shells = [pyscf_shell_to_bagel_shell(sh) for sh in aux_shells]
        aux_bagel_basis = {element: aux_bagel_shells}
        with open(auxoutput_file, 'w') as f:
            json.dump(aux_bagel_basis, f, indent=2)
        print(f"Wrote BAGEL auxiliary basis to {auxoutput_file}")
