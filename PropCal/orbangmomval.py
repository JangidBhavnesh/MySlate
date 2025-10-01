import numpy as np
from functools import reduce
from scipy.optimize import fsolve
from itertools import product
import sympy as sp
from pyscf import lib
from pyscf.x2c import sfx2c1e

# Author: Bhavnesh Jangid
# To compute the expectation values of <ci|Lx/Ly/Lz|ci>
# Also, <S,Ms|Si|S,Ms> for a given spin S
# Also, the magnetic moment which is J = L + gS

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
    elif isinstance(origin,tuple):
        center = origin
    else:
        raise RuntimeError ("Gauge origin must be a string or tuple")
    return center

def _get_lxyz_integrals(mol, origin='CHARGE_CENTER', pcc=True):
    '''
    Note these integrals are antisymm.
    '''
    center = get_guage_origin(mol,origin)
    if pcc:
        x2cobj = sfx2c1e.SpinFreeX2C(mol)
        with mol.with_rinv_origin(center):
            xmol = x2cobj.get_xmol()[0]
            nao = xmol.nao
            xint = xmol.intor_symmetric('int1e_cg_irxp')
            pxpint = xmol.intor_symmetric('int1e_cg_spirxpsp').reshape(3,4,nao,nao)[:,3]
            c1 = 0.5/lib.param.LIGHT_SPEED
            ints = x2cobj.picture_change((xint, pxpint * c1**2))
    else:
        with mol.with_common_orig(center):
            ints = mol.intor('int1e_cg_irxp', comp=3)
    
    return ints

def _get_soc_integrals(mol, origin='CHARGE_CENTER'):
    from pyscf.siso import socaddons
    hso = socaddons.socintegrals(mol, somf=True, amf=True, mmf=False,
                                 soc1e=True, soc2e=True, ham='DK', dm=None)
    hso /= 1j
    return hso.real

def _basis_transformation(ints, mo_cas):
    ints_mo_basis = np.asarray([reduce(np.dot, (mo_cas.T, int_, mo_cas)) for int_ in ints])
    return ints_mo_basis


def _get_dipole_integrals(mol, origin='CHARGE_CENTER'):
    center = get_guage_origin(mol,origin)
    with mol.with_common_orig(center):
        ao_dip = mol.intor_symmetric('int1e_r', comp=3)
    return ao_dip

def get_alpha_beta_electrons(n, m):
    '''
    n: number of electrons
    m: multiplicity
    '''
    a = (n + m - 1) // 2
    return a, n - a

def _get_L2mat(mc, modelspace, origin='CHARGE_CENTER'):
    '''
    Function to get the L2 matrix:
    '''
    
    nstates = len(mc.ci)
    ncas = mc.ncas
    nelecas = mc.nelecas

    mo_cas = mc.mo_coeff[:, mc.ncore:mc.ncas+mc.ncore]
    ints_mo = _basis_transformation(_get_lxyz_integrals(mc._scf.mol, origin, pcc=True), mo_cas)
    ints_so = _basis_transformation(_get_soc_integrals(mc._scf.mol, origin), mo_cas)
    ints_dip = _basis_transformation(_get_dipole_integrals(mc._scf.mol, origin), mo_cas)

    modelspace = sorted(modelspace, key=lambda x: x[1])
    modelspace = [x[:2] for x in modelspace]  # Keep only nroots and imult
    
    orbangmoment = []
    amfiinterac = []
    edipinterac = []

    nroot0 = 0
    for i, (nroots, imult) in enumerate(modelspace):
        solver = mc.fcisolver.fcisolvers[i]

        orbLmat = np.zeros((3, nroots, nroots), dtype=ints_mo.dtype)
        amfimat = np.zeros((3, nroots, nroots), dtype=ints_mo.dtype)
        edipmat = np.zeros((3, nroots, nroots), dtype=ints_mo.dtype)

        ci_slice = mc.ci[nroot0:nroot0+nroots]

        ijpairs = list(product(range(nroots), repeat=2))
        for i, j in ijpairs:
            tdm1 = solver.trans_rdm1(ci_slice[i], ci_slice[j],ncas, nelecas)
            orbLmat[:, i, j] = np.tensordot(ints_mo, tdm1, axes=([1, 2], [0, 1])).real
            amfimat[:, i, j] = np.tensordot(ints_so, tdm1, axes=([1, 2], [0, 1])).real
            edipmat[:, i, j] = -np.tensordot(ints_dip, tdm1, axes=([1, 2], [0, 1])).real


        orbangmoment.append(orbLmat)
        amfiinterac.append(amfimat)
        edipinterac.append(edipmat)
        
        nroot0 += nroots

    return orbangmoment, amfiinterac, edipinterac

def _get_lvalues(mc, modelspace):
    """
    """
    Lmats = np.asarray(_get_L2mat(mc, modelspace)[0][0])  # Retrieve the L-matrix
    L2 = sum(np.dot(l.conj().T, l) for l in Lmats)
    def lval_equation(x, L2val):
        return x**2 + x - L2val

    print(L2)
    L2val = np.diag(L2)

    lval = fsolve(lval_equation, np.sqrt(L2val), args=L2val)
    assert np.all(lval >= 0)
    return lval

def spin_operators(S_val):
    """
    Return (Sx, Sy, Sz) as a numpy array of shape (3, n, n)
    for a given spin S (can be int or half-int).
    """
    S = sp.Rational(S_val)
    hbar = sp.S(1)
    nstates = int(2 * S + 1)
    msvals = sorted([S - i for i in range(nstates)])
    dim = len(msvals)
    ms_index = {ms: i for i, ms in enumerate(msvals)}

    Sx = sp.Matrix.zeros(dim)
    Sy = sp.Matrix.zeros(dim)
    Sz = sp.Matrix.zeros(dim)

    for ms in msvals:
        i = ms_index[ms]
        Sz[i, i] = hbar * ms
        for delta, sign in [(+1, 1), (-1, 1)]:
            ms_new = ms + delta
            if ms_new in ms_index:
                j = ms_index[ms_new]
                coeff = hbar * sp.sqrt(S * (S + 1) - ms * ms_new) / 2
                Sx[j, i] += coeff
                Sy[j, i] += -sp.I * coeff if delta == +1 else sp.I * coeff

    Sx_np = np.array(Sx.evalf(), dtype=np.complex128)
    Sy_np = np.array(Sy.evalf(), dtype=np.complex128)
    Sz_np = np.array(Sz.evalf(), dtype=np.complex128)
    return Sx_np, Sy_np, Sz_np

def _get_1e_prop(mc, modelspace, origin='CHARGE_CENTER'):
    lmat, amfimat, edipmat = _get_L2mat(mc, modelspace, origin)
    # modelspace = sorted(modelspace, key=lambda x: x[1])
    # spinstates = [(g[1]-1)/2 for g in modelspace for _ in range(g[0])]
    # spininter = [np.stack(spin_operators(S), axis=0) for S in spinstates]
    return lmat, amfimat, edipmat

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

    lval = _get_lvalues(mc, [(3, 2),])
    print(lval)
    # lval = [1,1,1] = 2P State

