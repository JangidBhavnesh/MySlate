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
    spin = 2,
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
    J = [np.einsum('pqrs,rs->pq', eri, d) for d in dm]
    K = [np.einsum('pqrs,qr->ps', eri, d) for d in dm]
    return J, K

def get_veff(mol, dm):
    J, K = get_JK(mol, dm)
    return J[0] + J[1] - K[0]

def get_fock(mol, dm):
    hcore = get_hcore(mol)
    veff = get_veff(mol, dm)
    return [hcore + veff, hcore + veff]

def compute_energy(mol, dm):
    energy_nuc = mol.energy_nuc()
    fock = get_fock(mol, dm)
    veff = get_veff(mol, dm)
    fock[0] -= 0.5 * veff
    fock[1] -= 0.5 * veff
    return np.einsum('pq,qp->', fock[0], dm[0]) + np.einsum('pq,qp->', fock[1], dm[1]) + energy_nuc

def eigh(fock, ovlp):
    mo_energyalpha, mo_coeffalpha =  scipy.linalg.eigh(fock[0], ovlp)
    mo_energybeta, mo_coeffbeta =  scipy.linalg.eigh(fock[1], ovlp)
    return (mo_energyalpha, mo_energybeta), (mo_coeffalpha, mo_coeffbeta)

def construct_dm(mo_coeff, nalpha, nbeta):
    dm = [mo_coeff[0][:, :nalpha] @ mo_coeff[0][:, :nalpha].conj().T,
          mo_coeff[1][:, :nbeta] @ mo_coeff[1][:, :nbeta].conj().T]
    return dm

def get_ovlp(mol):
    return mol.intor('int1e_ovlp')

def kernel(mol, dm=None, max_cycles=100):

    spin = mol.spin
    nelec = mol.nelectron
    nalpha = (nelec + spin) // 2
    nbeta = (nelec - spin) // 2

    ovlp = get_ovlp(mol)

    if dm is None:
        dm = [np.eye(mol.nao), np.eye(mol.nao)]
        dm[0][np.diag_indices(dm[0].shape[0])][:nalpha] = 1
        dm[1][np.diag_indices(dm[1].shape[0])][:nbeta] = 1

    fock = get_fock(mol, dm)
    mo_energy, mo_coeff = eigh(fock, ovlp)
    dm = construct_dm(mo_coeff, nalpha, nbeta)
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
        dm = construct_dm(mo_coeff, nalpha, nbeta)
        energy = compute_energy(mol, dm)

        de = energy - elast
        ddm = max(np.linalg.norm(dm[0] - dmlast[0]), np.linalg.norm(dm[1] - dmlast[1]))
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
eref = scf.UHF(mol).kernel()

print("Energy calculated by PySCF:", eref)
print("Energy calculated by custom implementation:", ecal)
print("Energy difference:", eref - ecal)