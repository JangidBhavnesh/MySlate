import numpy as np
import scipy
from pyscf import gto, scf

'''
Objective: Implement a Restricted Hartree-Fock (RHF) calculation using integral and basis
provided from PySCF.
'''

mol = gto.Mole(
    atom = '''
    O 0 0 0
    H 0 -1 0
    H 0 1 0
    ''',
    basis = 'CC-PVDZ',
    charge = 0,
    spin = 0,
)
mol.build()

ERI = None
def get_hcore(mol):
    t = mol.intor('int1e_kin')
    v = mol.intor('int1e_nuc')
    return t + v

# Globally defining the integrals once.
def geteri(mol):
    global ERI
    if ERI is None: 
        ERI = mol.intor('int2e')
    return ERI

def get_JK(mol, dm):
    eri = geteri(mol)
    J = np.einsum('pqrs,rs->pq', eri, dm)
    K = np.einsum('pqrs,qr->ps', eri, dm)
    return J, K

def get_veff(mol, dm):
    J, K = get_JK(mol, dm)
    return J - 0.5*K

def get_fock(mol, dm):
    hcore = get_hcore(mol)
    veff = get_veff(mol, dm)
    return hcore + veff

def compute_energy(mol, dm):
    energy_nuc = mol.energy_nuc()
    fock = get_fock(mol, dm)
    fock -= 0.5 * get_veff(mol, dm=dm)
    return np.einsum('pq,qp->', fock, dm) + energy_nuc

def eigh(fock, ovlp):
    mo_energy, mo_coeff =  scipy.linalg.eigh(fock, ovlp)
    return mo_energy, mo_coeff

def construct_dm(mo_coeff, nocc):
    dm = 2 * mo_coeff[:, :nocc] @ mo_coeff[:, :nocc].conj().T
    return dm

def get_ovlp(mol):
    return mol.intor('int1e_ovlp')

def kernel(mol, dm=None, max_cycles=100):

    nocc = mol.nelectron // 2
    hcore = get_hcore(mol)
    ovlp = get_ovlp(mol)

    if dm is None:
        dm = np.eye(mol.nao)
        dm[np.diag_indices(dm.shape[0])][:nocc] = 2.0  
    
    fock = get_fock(mol, dm)
    mo_energy, mo_coeff = eigh(fock, ovlp)
    dm = construct_dm(mo_coeff, nocc)
    energy = compute_energy(mol, dm)

    elast = energy
    dmlast = dm

    de = 1e10
    ddm = 1e10
    normgrad = 1e10
    conv = False

    for iter in range(max_cycles):
        fock = get_fock(mol, dm)
        mo_energy, mo_coeff = eigh(fock, ovlp)
        dm = construct_dm(mo_coeff, nocc)
        energy = compute_energy(mol, dm)

        de = energy - elast
        ddm = np.linalg.norm(dm - dmlast)
        elast = energy
        dmlast = dm

        print("Iter:", iter, "Energy:", energy, "de:", de, "ddm:", np.linalg.norm(ddm))

        if abs(de) < 1e-8 or np.linalg.norm(ddm) < 1e-8:
            conv = True
            print("Convergence achieved.")
            break

    return conv, energy, mo_coeff, mo_energy
runSCF = kernel

ecal = runSCF(mol)[1]

# Reference Energy
eref = scf.RHF(mol).kernel()

print("Energy calculated by PySCF:", eref)
print("Energy calculated by custom implementation:", ecal)
print("Energy difference:", eref - ecal)