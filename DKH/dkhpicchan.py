import numpy as np
import scipy
from functools import reduce
from pyscf import lib

'''
I will implement the DKH property integrals. Probably later..
'''

c  = lib.param.LIGHT_SPEED

def _uncontract_mol(mol, xuncontract=None):
    '''mol._basis + uncontracted steep functions'''
    pmol, contr_coeff = mol.decontract_basis(atoms=xuncontract)
    contr_coeff = scipy.linalg.block_diag(*contr_coeff)
    return pmol, contr_coeff

def _basis_trans(mat, transmat):
    return reduce(np.dot, (transmat.conj().T, mat, transmat))

def fpFW(mol):
    '''
    '''
    xmol, contr_coeff = _uncontract_mol(mol)

    t = xmol.intor_symmetric('int1e_kin')
    v = xmol.intor_symmetric('int1e_nuc')
    s = xmol.intor_symmetric('int1e_ovlp')
    pVp = xmol.intor_symmetric('int1e_pnucp')

    teignval, realTp2 = scipy.linalg.eigh(t, s)

    vmom = _basis_trans(v, realTp2)
    pVpmom = _basis_trans(pVp, realTp2)
    c2 = c * c
    Epi = np.sqrt(c2 + 2 * teignval) * c
    Epi_plus_c2 = Epi + c2
    two_pi = 2 * Epi
    Ai = np.sqrt(Epi_plus_c2 / two_pi)
    Bi = c / np.sqrt(two_pi * Epi_plus_c2)
    Ri = np.sqrt(2 * teignval) * c / Epi_plus_c2
    E0 = 2 * teignval * c2 / Epi_plus_c2

    Av = np.einsum('ij,i,j->ij', vmom, Ai, Ai)
    Aw = np.einsum('ij,i,j->ij', pVpmom, Bi, Bi)
    El = np.einsum('ij,ij->ij', Av, Aw)
    Es = np.einsum('ij,i,j->ij', Aw, 1/Ri, 1/Ri) + np.einsum('ij,i,j->ij', Av, Ri, Ri)
    Ol = np.einsum('ij,j->ij', Aw, 1/Ri) - np.einsum('ij,j->ij', Av, Ri)
    Os = np.einsum('ij,i->ij', Aw, 1/Ri) - np.einsum('ij,j->ij', Av, Ri)
    p2Treal = scipy.linalg.eigh(realTp2)
    return Epi, E0, El, Es, Ol, Os, Ai, Bi, Ri, p2Treal


def parametrization(dkhorder=2):
    n = max(4, dkhorder)
    return np.cumprod([1] + [1/(i+1) for i in range(1, n)])


import numpy as np

def dkh_cofu_spec(a: np.ndarray, m: int) -> np.ndarray:
    
    # Ensure numpy array
    a = np.asarray(a, dtype=float)
    c = np.zeros(m, dtype=float)
    b = np.zeros(m+1, dtype=float)

    # Fortran indexing shift: a(1) → a[0]
    c[0] = a[m-2]             # c(1) = a(m-1)

    for i in range(2, m):     # i=2..m-1
        c[i-1] = a[i-2] * a[m-i-1] * ((-1)**(i-1))

    c[m-1] = a[m-2] * ((-1)**(m-1))  # c(m)

    b[0] = a[m-1]             # b(1) = a(m)
    for i in range(2, m+1):   # i=2..m
        b[i-1] = a[i-2] * a[m-i] * ((-1)**(i-1))

    b[m] = a[m-1] * ((-1)**m)  # b(m+1)

    # Update c and b
    for i in range(1, m+1):   # i=1..m
        c[i-1] -= b[i-1]
        b[i] += b[i-1]

    if abs(b[m]) > 1.0e-12:
        raise ValueError(f"Error in dkh_cofu_spec: b(m+1) = {b[m]}")

    return c


def dkh_ham(mol, dkhorder):
    propord = 2
    vord = 2 * propord
    Epi, E0, El, Es, Ol, Os, Ai, Bi, Ri, p2Treal = fpFW(mol)
    dkcof = parametrization(dkhorder)
    nao = El.shape[0]

    wsav = np.zeros((dkhorder, nao, nao))
    # Initialize
    emat = np.zeros((dkhorder, nao, nao))
    emat[0] = El
    rermat = np.zeros((dkhorder, nao, nao))
    rermat[0] = Es
    ormat  = np.zeros((dkhorder, nao, nao))
    ormat[0] = Ol
    romat = np.zeros((dkhorder, nao, nao))
    romat[0] = Os

    cout = 0

    for ord in range(propord):
        emat_ = np.zeros_like(emat)
        rermat_ = np.zeros_like(rermat)
        ormat_ = np.zeros_like(ormat)
        romat_ = np.zeros_like(romat)

        denom = Epi[:, None] + Epi[None, :]
        wrmat = np.einsum('ij, ij->ij', ormat[ord], 1/denom)
        rwmat = np.einsum('ij, ij->ij', -romat[ord], 1/denom)

        if ord < propord:
            wsav[2*ord] = wrmat
            wsav[2*ord+1] = rwmat

        k = ord
        ifodd = True
        t1 = ormat[k]
        t2 = romat[k]
        
        m = vord/ord

        
        for j in range(m-1):
            coeffs = dkh_cofu_spec(vord, )


    return E0, El, Es, Ol, Os, Ai, Bi, Ri, p2Treal, dkcof

if __name__ == '__main__':
    import numpy as np
    from pyscf import gto, scf

    mol = gto.M(atom='''Zn 0 0 0''',basis='ano@5s4p2d1f',verbose=0)
    fpFW(mol)
