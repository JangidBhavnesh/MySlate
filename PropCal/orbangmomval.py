import numpy as np
from functools import reduce
from scipy.optimize import fsolve

# Author: Bhavnesh Jangid
# To compute the expectation values of <ci|Lx/Ly/Lz|ci>

def get_guage_origin(mol,origin):
    '''
    Adding this function here, to avoid depandancies on pyscf-forge
    '''
    charges = mol.atom_charges()
    coords  = mol.atom_coords()
    mass    = mol.atom_mass_list()
    if isinstance(origin,str):
        if origin.upper() == 'COORD_CENTER':
            center = (0,0,0)
        elif origin.upper() == 'MASS_CENTER':
            center = mass.dot(coords) / mass.sum()
        elif origin.upper() == 'CHARGE_CENTER':
            center = charges.dot(coords)/charges.sum()
        else:
            raise RuntimeError ("Gauge origin is not recognized")
    elif isinstance(center,str):
        center = origin
    else:
        raise RuntimeError ("Gauge origin must be a string or tuple")
    return center

def _get_lxyz_integrals(mol, origin):
    '''
    Note these integrals are antisymm.
    '''
    center = get_guage_origin(mol,origin)
    with mol.with_common_orig(center):
        ints = mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    # [assert np.allclose(ints[i], -ints[i].T) for i in range(3)]
    return ints

def _basis_transformation(ints, mo_cas):
    ints_mo_basis = np.asarray([reduce(np.dot, (mo_cas.T, int_, mo_cas)) for int_ in ints])
    return ints_mo_basis

def _get_L2mat(mc, origin='CHARGE_CENTER'):
    '''
    Function to get the L2 matrix:
    '''
    nstates = len(mc.ci)
    solver = mc.fcisolver.fcisolvers[0]
    mo_cas = mc.mo_coeff[:, mc.ncore:mc.ncas+mc.ncore]
    ints_mo = _basis_transformation(_get_lxyz_integrals(mc._scf.mol, origin), mo_cas)

    # Initializing the L-matrix (Lx, Ly, Lz)
    lmatx = np.zeros((3, nstates, nstates), dtype=ints_mo.dtype)

    # <Lx> = lx * <ci_i|ap^\dagge aq|ci_j>
    for i in range(nstates):
        for j in range(nstates):
            tdm1 = solver.trans_rdm12(mc.ci[i], mc.ci[j], mc.ncas, mc.nelecas)[0]
            lmatx[:, i, j] = np.tensordot(ints_mo, tdm1, axes=([1, 2], [0, 1]))

    # Calculate L^2
    L2 = sum(np.dot(l.conj().T, l) for l in lmatx)    
    return L2, lmatx[0], lmatx[1], lmatx[2] #L2, Lx, Ly, Lz

def _get_lvalues(mc):
    """
    """
    L2 = _get_L2mat(mc)[0]  # Retrieve the L-matrix
    def lval_equation(x, L2val):
        return x**2 + x - L2val

    L2val = np.diag(L2)

    lval = fsolve(lval_equation, np.sqrt(L2val), args=L2val)
    assert np.all(lval >= 0)
    return lval

if __name__ == '__main__':
    from pyscf import gto, scf , mcscf
    from pyscf.mcscf import avas
    from pdftsoc.soc import sochelper

    mol = gto.M(atom='B 0 0 0', 
                basis='ano@4s3p2d1f', 
                spin=1, 
                verbose=4, 
                max_memory=10000).build()

    mf = scf.RHF(mol).sfx2c1e()
    mf.kernel()

    mo_coeff = avas.kernel(mf, ['B 2s', 'B 2p'], minao=mol.basis)[2]

    mc = mcscf.CASSCF(mf, 4, 3)
    mc = sochelper.sacasscf_solver(mc, [(3, 2),])
    mc.kernel(mo_coeff)

    lval = _get_lvalues(mc)
    # lval = [1,1,1] = 2P State

