#!/usr/bin/env python
'''
An example of using SMD solvent models in the mean-field calculation and CASCI calculations.
'''

from pyscf import gto, scf, solvent, mcscf, lib, mcpdft
from pyscf.scf.hf import RHF
from pyscf.solvent import SMD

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

def compare_dft_pdft(e1, e2):
    print("DFT Energy: ", f"{e1:.10f}", "Eh")
    print("PDFT Energy: ", f"{e2:.10f}", "Eh")
    print("Difference: ", f"{(e1 - e2):.7e}")

mol = get_mol()
mol.build()

# To use the SMD solvent model, one should create a solvent object and 
# pass it to the respective SCF/CAS object.
smdsol = SMD(mol)
smdsol.solvent = 'methanol'

# In the single determinant limit, the MC-PDFT is DFT Energy with density obtained from the HF.
# To check the accuracy of the SMD implementation for the MC-PDFT calculations, I am doing these tests

test_vanillaA = 0
test_vanillaB = 0
test_vanillaC = 0

# MC-PDFT == DFT Energy with density obtained from the HF and in single determinant limit, MC-PDFT == DFT Energy
if test_vanillaA:
    mf = scf.RHF(mol)
    mf.kernel()

    dm = mf.make_rdm1()
    
    dftref = scf.RKS(mol)
    dftref.xc = 'pbe'
    dftref.max_cycle = 0
    dftref.kernel(dm0=dm)
    
    e_ref = dftref.e_tot

    mc = mcpdft.CASCI(mf, 'tPBE0', 2, 4)
    e_pdft = mc.kernel(mf.mo_coeff)[0]

    compare_dft_pdft(e_ref, e_pdft)

if test_vanillaB:
    mf = scf.RHF(mol)
    mf.kernel()

    mfdft = scf.RKS(mol)
    mfdft.xc = 'HF' # Note: (HF, HF) will not results in the same energy, see the documentation
    mfdft.kernel()

    compare_dft_pdft(mf.e_tot, mfdft.e_tot)

if test_vanillaC:
    mf = scf.RHF(mol)
    mf = solvent.SMD(mf, smdsol)
    mf.kernel()

    mfdft = scf.RKS(mol)
    mfdft.xc = 'HF'
    mfdft = solvent.SMD(mfdft, smdsol)
    mfdft.kernel()

    compare_dft_pdft(mf.e_tot, mfdft.e_tot)
