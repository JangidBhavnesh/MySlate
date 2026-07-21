#!/usr/bin/env python

'''
Benchmarking OpenMolcas's LPDFT Implementation.
Author: Bhavnesh Jangid
'''

import numpy as np
import sys

from pyscf import gto, scf, mcpdft, df, lib
from pyscf.csf_fci import csf_solver

from mrh.my_pyscf.tools.molcas2pyscf import get_mol_from_h5
from mrh.my_pyscf.tools.molcas2pyscf import get_mo_from_h5


'''
Note For Future Developers:
In PySCF, the E_ot energies are compared to OpenMolcas's, via using similar angular 
and radial grids. Look the pyscf/pyscf/mcpdft/tests/test_mcpdft.py.
That resulted in a nice comparison of the energies, but the grids are not exactly 
the same. The OpenMolcas grids were prunned even when you are using NoPrune option.

Therefore, to compare the the on-top potential and the specially the factors that
depends on it like the L-PDFT energies, MC-PDFT gradients reading the OpenMolcas's
grids becomes necessary.
'''

def read_openmolcas_grid(gridfile):
    '''
    Read a formatted OpenMolcas GRIDFILE.
    The GRIDFILE is a text file with four columns: x, y, z, final partitioned
    weight. Coordinates are in bohr and weights are in atomic units.
    '''
    grid = np.loadtxt(gridfile)
    if grid.ndim != 2 or grid.shape[1] != 4:
        raise ValueError('OpenMolcas GRIDFILE must have four columns: x y z weight')
    return np.asarray(grid[:, :3], order='C'), np.asarray(grid[:, 3], order='C')


def update_pyscf_grids(mc, coords, weights):
    '''
    Overwrite the Pyscf grids with the OpenMolcas grid coordinates 
    and weights on the PySCF OT grid.
    '''
    mc.otfnal.grids.coords = coords
    mc.otfnal.grids.weights = weights
    mc.otfnal.grids.non0tab = None
    return weights.size


def pin_openmolcas_grid(mc, gridfile):
    '''
    This wrapper is also required to make sure the PySCF grids are consistently 
    updated with the OpenMolcas's grids. Keep a GRIDFILE installed through 
    LPDFT's internal ot.reset call.

    Since, lpdft.make_lpdft_ham_ calls ot.reset(mol=mc.mol), and PySCF's default
    grid reset clears coords/weights.  This wrapper reinstalls the OpenMolcas
    grid immediately after every reset so mc.kernel() uses the GRIDFILE for
    the actual LPDFT Hamiltonian and final energies.
    '''

    coords, weights = read_openmolcas_grid(gridfile)
    reset = mc.otfnal.reset

    def reset_with_openmolcas_grid(mol=None):
        reset(mol=mol)
        update_pyscf_grids(mc, coords, weights)
        return mc.otfnal

    mc.otfnal.reset = reset_with_openmolcas_grid
    return update_pyscf_grids(mc, coords, weights)



def test_methane_singlet_states(h5filename, gridfile=None):
    '''
    OpenMolcas Input:
&GATEWAY
TITLE=Methane
EXPERT
Coord
5

   C       -4.18597        3.05687       -0.00000
   H       -3.09377        3.05687       -0.00000
   H       -4.55003        2.04841        0.20821
   H       -4.55004        3.38079       -0.97746
   H       -4.55004        3.74142        0.76925
Group=NoSym
BASIS=CC-PVDZ
Verbose
NOCD

&SEWARD
Grid Input
RQuad=TA
NR=100
LMAX=41
NOPrun
NOSCreening
WriteGrid ! This keyword to generate the GRIDFILE used for consitency in PySCF.
end of Grid input

&SCF

>>> COPY $CurrDir/$Project.ScfOrb INPORB


&RASSCF
lumorb
Symmetry = 1
Spin     = 1
Charge   = 0
NACTEL   = 2 0 0
RAS2     = 4
CiRoot   = 4 4 1
THRS = 1.0e-10 1.0e-05 1.0e-05
LPDF


&MCPDFT
 Func  = T:PBE
 LPDF
 MSPD
 WJOB   

'''

    mol = get_mol_from_h5 (h5filename, 
                           output='test_1_methane_singlet.log', 
                           verbose=lib.logger.DEBUG, max_memory=10000)
    
    # Just the initialization:
    mf = scf.RHF(mol)

    mo_coeff = get_mo_from_h5 (mol, h5filename)

    nroots = 4
    mc = mcpdft.CASCI(mf, 'tpbe', 4, (1,1), )
    mc.fcisolver = csf_solver(mol, smult=1)
    mc.fcisolver.nroots = nroots
    mc.mo_coeff = mo_coeff

    mc = mc.multi_state ([1/nroots, ]*nroots, "lin")
    ngrid = pin_openmolcas_grid(mc, gridfile)
    print('Using OpenMolcas GRIDFILE for LPDFT kernel:', gridfile)
    print('OpenMolcas GRIDFILE points:', ngrid)

    mc.kernel(mo_coeff=mo_coeff, dump_chk=False)

    e_mcscf = mc.e_mcscf
    e_states = mc.e_states

    e_mcscf_ref = [-40.17984509,
                   -39.75349287,
                   -39.68294160,
                   -39.68294052]
    
    e_states_ref = [-40.45517901,
                    -40.01134519,
                    -39.94949528,
                    -39.94947827]

    # Difference:
    print('State  Method     PySCF       OpenMolcas       Difference')
    for i in range(nroots):
        print(f'{i+1:5d} MCSCF  {e_mcscf[i]:14.8f}  {e_mcscf_ref[i]:14.8f}  {e_mcscf[i]-e_mcscf_ref[i]:14.2e}')
    for i in range(nroots):
        print(f'{i+1:5d} L-PDFT  {e_states[i]:14.8f}  {e_states_ref[i]:14.8f}  {e_states[i]-e_states_ref[i]:14.2e}')


def test_methane_triplet_states(h5filename, gridfile=None):
    '''
    OpenMolcas Input:
&GATEWAY
TITLE=Methane
EXPERT
Coord
5

   C       -4.18597        3.05687       -0.00000
   H       -3.09377        3.05687       -0.00000
   H       -4.55003        2.04841        0.20821
   H       -4.55004        3.38079       -0.97746
   H       -4.55004        3.74142        0.76925
Group=NoSym
BASIS=CC-PVDZ
Verbose
NOCD

&SEWARD
Grid Input
RQuad=TA
NR=100
LMAX=41
NOPrun
NOSCreening
WriteGrid ! This keyword to generate the GRIDFILE used for consitency in PySCF.
end of Grid input

&SCF

>>> COPY $CurrDir/$Project.ScfOrb INPORB


&RASSCF
lumorb
Symmetry = 1
Spin     = 3
Charge   = 0
NACTEL   = 2 0 0
RAS2     = 4
CiRoot   = 4 4 1
THRS = 1.0e-10 1.0e-05 1.0e-05
LPDF


&MCPDFT
 Func  = T:PBE
 LPDF
 MSPD
 WJOB   

'''

    mol = get_mol_from_h5 (h5filename, 
                           output='test_1_methane_triplet.log', 
                           verbose=lib.logger.DEBUG, max_memory=10000)
    
    # Just the initialization:
    mf = scf.RHF(mol)

    mo_coeff = get_mo_from_h5 (mol, h5filename)

    nroots = 4
    mc = mcpdft.CASCI(mf, 'tpbe', 4, (2,0), )
    mc.fcisolver = csf_solver(mol, smult=3)
    mc.fcisolver.nroots = nroots
    mc.mo_coeff = mo_coeff

    mc = mc.multi_state ([1/nroots, ]*nroots, "lin")
    ngrid = pin_openmolcas_grid(mc, gridfile)
    print('Using OpenMolcas GRIDFILE for LPDFT kernel:', gridfile)
    print('OpenMolcas GRIDFILE points:', ngrid)

    mc.kernel(mo_coeff=mo_coeff, dump_chk=False)

    e_mcscf = mc.e_mcscf
    e_states = mc.e_states

    e_mcscf_ref = [-39.78326330,
-39.73265884,
-39.70706778,
-39.19527024]
    
    e_states_ref = [-40.03766607,
-39.99883281,
-39.97215393,
-39.50127566]

    # Difference:
    print('State  Method     PySCF       OpenMolcas       Difference')
    for i in range(nroots):
        print(f'{i+1:5d} MCSCF  {e_mcscf[i]:14.8f}  {e_mcscf_ref[i]:14.8f}  {e_mcscf[i]-e_mcscf_ref[i]:14.8f}')
    for i in range(nroots):
        print(f'{i+1:5d} L-PDFT  {e_states[i]:14.8f}  {e_states_ref[i]:14.8f}  {e_states[i]-e_states_ref[i]:14.8e}')


if __name__ == '__main__':
    
    if len(sys.argv) < 4:
        raise SystemExit('usage: {} methane.rasscf.h5 methane.rasscf.h5 [OpenMolcas GRIDFILE]'.format(sys.argv[0]))

    h5filename_singlet = sys.argv[1]
    h5filename_triplet = sys.argv[2]
    gridfile = sys.argv[3]

    print("Grid file:", gridfile)
    print("Singlet reference H5 file:", h5filename_singlet)
    test_methane_singlet_states(h5filename_singlet, gridfile)
    print("Triplet reference H5 file:", h5filename_triplet)
    test_methane_triplet_states(h5filename_triplet, gridfile)