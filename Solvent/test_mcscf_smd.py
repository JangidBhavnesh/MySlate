#!/usr/bin/env python
'''
An example of using SMD solvent models in the mean-field calculation and CASCI calculations.
'''

from pyscf import gto, scf, solvent, mcscf, lib
from pyscf.scf.hf import RHF
from pyscf.solvent import SMD

# In order to use the implicit solvent model for the CAS calculations,
# we need to create the solvent object for the MC-SCF object.

# Note: there are two ways to include the implicit solvent effect in the calculations:
# 1) Frozen: Use the mean-field density matrix to evaluate the solvent effect and add that to Hamiltonian
# 2) SCRF: Self-consistently include the solvent effect in the CAS calculations

# To check the accuracy of the SMD implementation for the CASCI calculations, I am performing the CAS calculation
# with active space (2e, 4o) such that the CAS energy should be equals to the SCF energy.

def get_mol(basis='6-31G', charge=0, spin=0, verbose=lib.logger.INFO, max_memory=120000):
    mol = gto.Mole()
    mol.atom = '''
        C        0.000000    0.000000             -0.542500
        O        0.000000    0.000000              0.677500
        H        0.000000    0.9353074360871938   -1.082500
        H        0.000000   -0.9353074360871938   -1.082500
            '''
    mol.basis = basis
    mol.charge = charge
    mol.spin = spin
    mol.max_memory = max_memory
    mol.verbose = verbose
    mol.output = 'smd_casci.log'
    return mol

def compare_mf_cas(mf, mc):
    e_scf = mf.e_tot
    e_cas = mc.e_tot
    print("SCF with SMD: ", e_scf)
    print("CAS with SMD: ", e_cas)
    print("Difference: ", f"{abs(e_scf - e_cas):.10f}")

mol = get_mol()
mol.build()

# To use the SMD solvent model, one should create a solvent object and 
# pass it to the respective SCF/CAS object. 
# Why?: See https://github.com/JangidBhavnesh/pyscf/issues/1
smdsol = SMD(mol)
smdsol.solvent = 'methanol'

test1 = 1
test2 = 1
test3 = 1
# Test-1: SCRF Procedure
if test1:
    mf = scf.RHF(mol)
    mf = solvent.SMD(mf, smdsol)
    mf.kernel()

    mc = mcscf.CASCI(mf, 2, 4)
    mc = solvent.SMD(mc, smdsol)
    mc.kernel()

    compare_mf_cas(mf, mc)    
    del mc

    # Also CASSCF
    mc = mcscf.CASSCF(mf, 2, 4)
    mc = solvent.SMD(mc, smdsol)
    mc.kernel()

    compare_mf_cas(mf, mc)
    del mf, mc

# Test-2: Frozen Density
if test2:
    # I can run the atomic HF and use that density to evaluate the solvent effect
    # for both MF and CAS calculations.
    from pyscf.scf.hf import RHF
    dm = RHF(mol).get_init_guess(mol, 'atom')
    
    smdsol.frozen = True # For this we need to pass the density matrix as well

    mf = scf.RHF(mol)
    mf = solvent.SMD(mf, smdsol, dm=dm)
    mf.kernel()

    mc = mcscf.CASCI(mf, 2, 4)
    mc = solvent.SMD(mc, smdsol, dm=dm)
    mc.kernel()

    compare_mf_cas(mf, mc)
    del mc

    # Also CASSCF
    mc = mcscf.CASSCF(mf, 2, 4)
    mc = solvent.SMD(mc, smdsol)
    mc.kernel()

    compare_mf_cas(mf, mc)
    del mf, mc


# Test-3: Different solvent and density_fitting
if test3:
    # Reference density matrix
    dm = RHF(mol).get_init_guess(mol, 'atom')
    
    mf = scf.RHF(mol).density_fit()
    mf = solvent.SMD(mf, smdsol, dm=dm)
    mf.kernel()

    mc = mcscf.CASCI(mf, 2, 4)
    mc = solvent.SMD(mc, smdsol, dm=dm)
    mc.kernel()

    compare_mf_cas(mf, mc)
    
    del mf, mc


