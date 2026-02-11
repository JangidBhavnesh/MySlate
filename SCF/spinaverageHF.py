import numpy as np
from pyscf import gto, scf


def get_vector_coup_coeffs(spin, norb, nelec):
    '''
    args:
        spin: float 
            total spin on the frag
        norb: int
            number of open-shell spatial orbitals
        nelec: int
            number of open-shell electrons
    returns:
        a, b: vector coupling coefficients for SAHF
    '''
    denom = (norb**2 - 1)*nelec**2
    a = norb/denom * (norb * nelec * (nelec - 1) 
                      + 0.5 * nelec * (nelec - 4) + 2.0 * spin * (spin + 1.0))
    b = (norb**2 / denom) * ((2.0 * nelec / norb) * (nelec - 1) 
                              + (nelec * (nelec - 4) / norb) + 4.0 * spin * (spin + 1.0))
    return a, b


def get_mo_occ(nmo, ncore, nopenlst, neleclst):
    '''
    args:
        nmo: int
            number of spatial orbitals
        ncore: int
            number of closed-shell orbitals
        nopenlst: list of int (nfrag,)
            list of open-shell orbital on each frag
        neleclst: list of int (nfrag,)
            list of number of electrons on each frag
    returns:
        mo_occ: list (nmo,)
            orbital occupation numbers for SAHF
    '''
    mo_occ = np.zeros(nmo)
    mo_occ[:ncore] = 2.0
    start = ncore
    for nopen, nelec in zip(nopenlst, neleclst):
        frac = float(nelec) / float(nopen)
        mo_occ[start:start + nopen] = frac
        start += nopen
    return mo_occ