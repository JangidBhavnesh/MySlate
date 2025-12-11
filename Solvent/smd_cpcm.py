#!/usr/bin/env python
import numpy as np
import scipy


# Test-1: PySCF SMD vs ORCA SMD for formaldehyde in water solvent
# I ran the RHF in water as solvent, I got the deviation of 1E-5,
# the difference is due to different type of electrostatic model used in
# PySCF and ORCA. 
# Orca uses C-PCM while PySCF uses IEF-PCM by default.
# I need to write a C-PCM based SMD model to reproduce ORCA results.
# SCF with SMD              :  -113.81751210069586
# SCF with ORCA SMD         :  -113.81757605066721
# Difference                :  6.394997134862024e-05

'''
! HF 6-31G TightSCF SMD(methanol)

%maxcore 120000

%cpcm
num_leb              302
end

*xyz 0 1
C        0.000000    0.000000             -0.542500
O        0.000000    0.000000              0.677500
H        0.000000    0.9353074360871938   -1.082500
H        0.000000   -0.9353074360871938   -1.082500
*
'''

# Orca's implementation utilization a different discretization of the
# surface and different electrostatic model (C-PCM) compared to PySCF's.
# Although, I was able to implement the C-PCM electrostatic model for SMD in PySCF,
# the difference in surface discretization still remains.


# Some Global flags to control the Electrostatic type
IEF_PCM = False
C_PCM = True


from pyscf.solvent import smd
smd_radii = smd.smd_radii
radii = smd.radii
logger = smd.logger
gen_grid = smd.gen_grid
pcm = smd.pcm

class _ORCA_SMD(smd.SMD):
    '''
    SMD solvent model based on C-PCM electrostatic model.
    
    # For these two things, i needed to rewrite this subclass:
    1. build needed to be modified to build C-PCM intermediates
    2. _get_vind needed to be modified to use symmetrized K matrix (although 
    not sure though if this is what is been done in ORCA but based on the limited information
    provided on Orca documentation this seems to be the case)
    
    Orca documentation stats that C-PCM is based on J. Phys. Chem. A, Vol. 102, No. 11, 1998, 
    which in my understanding uses symmetrized K matrix.
    '''

    def _get_vind(self, dms):
        print("Using ORCA style SMD with C-PCM electrostatics")
        if not self._intermediates:
            self.build()

        nao = dms.shape[-1]
        dms = dms.reshape(-1,nao,nao)
        if dms.shape[0] == 2:
            dms = (dms[0] + dms[1]).reshape(-1,nao,nao)

        K = self._intermediates['K']
        R = self._intermediates['R']
        R = (R + R.T) / 2.0  # Make sure R is symmetric

        v_grids_e = self._get_v(dms)
        v_grids = self.v_grids_n - v_grids_e

        b = np.dot(R, v_grids.T)

        # Let us symmetrize K matrix here
        K = (K + K.T)/2.0

        q = scipy.linalg.solve(K, b, assume_a='pos').T
        vK_1 = scipy.linalg.solve(K.T, v_grids.T, assume_a='pos')
        qt = np.dot(R.T, vK_1).T
        q_sym = (q + qt)/2.0

        vmat = self._get_vmat(q_sym)
        epcm = 0.5 * np.dot(q_sym[0], v_grids[0])
        self._intermediates['q'] = q[0]
        self._intermediates['q_sym'] = q_sym[0]
        self._intermediates['v_grids'] = v_grids[0]
        self._intermediates['dm'] = dms
        return epcm, vmat[0]


    def build(self, ng=None):
        if self.radii_table is None:
            radii_table = smd_radii(self.solvent_descriptors[2])
        else:
            radii_table = self.radii_table
        logger.info(self, 'radii_table %s', radii_table*radii.BOHR)
        mol = self.mol
        if ng is None:
            ng = gen_grid.LEBEDEV_ORDER[self.lebedev_order]

        self.surface = pcm.gen_surface(mol, rad=radii_table, ng=ng)
        self._intermediates = {}
        F, A = pcm.get_F_A(self.surface)
        D, S = pcm.get_D_S(self.surface, with_S=True, with_D=True)
        # SMD based on IEF-PCM
        if IEF_PCM:
            epsilon = self.eps
            f_epsilon = (epsilon - 1.0)/(epsilon + 1.0)
            DA = D*A
            DAS = np.dot(DA, S)
            K = S - f_epsilon/(2.0*np.pi) * DAS
            R = -f_epsilon * (np.eye(K.shape[0]) - 1.0/(2.0*np.pi)*DA)
        elif C_PCM:
            epsilon = self.eps
            if epsilon != float('inf'):
                f_epsilon = (epsilon-1.)/epsilon
            else:
                f_epsilon = 1.0
            K = S
            R = -f_epsilon * np.eye(K.shape[0])

        intermediates = {
            'S': S,
            'D': D,
            'A': A,
            'K': K,
            'R': R,
            'f_epsilon': f_epsilon
        }
        self._intermediates.update(intermediates)

        charge_exp  = self.surface['charge_exp']
        grid_coords = self.surface['grid_coords']
        atom_coords = mol.atom_coords(unit='B')
        atom_charges = mol.atom_charges()

        int2c2e = mol._add_suffix('int2c2e')
        fakemol = gto.fakemol_for_charges(grid_coords, expnt=charge_exp**2)
        fakemol_nuc = gto.fakemol_for_charges(atom_coords)
        v_ng = gto.mole.intor_cross(int2c2e, fakemol_nuc, fakemol)
        self.v_grids_n = np.dot(atom_charges, v_ng)
        return self

# First monkey patch the build method
smd.SMD.build = _ORCA_SMD.build
smd.SMD._get_vind = _ORCA_SMD._get_vind

# Then call the scf
from pyscf import gto, scf, lib

mol = gto.M(atom='''
        C        0.000000    0.000000             -0.542500
        O        0.000000    0.000000              0.677500
        H        0.000000    0.9353074360871938   -1.082500
        H        0.000000   -0.9353074360871938   -1.082500
        ''',
        basis='6-31g', charge=0, spin=0, max_memory=120000,
        verbose = lib.logger.INFO)

mf = scf.RHF(mol).SMD()
mf.with_solvent.solvent = 'methanol'
# mf.with_solvent.solvent_descriptors = [1.3328, 1.3323, 0.0, 0.0, 0.0, 78.3550, 0.0, 0.0]
mf.conv_tol = 1e-10
mf.kernel()

# Comparison with reference
ref = -113.817735142585 #-113.81757605066721           # Reference value from ORCA
print("SCF with SMD              : ", mf.e_tot)
print("SCF with ORCA SMD         : ", ref)  # Reference value from ORCA
print("Difference                : ", mf.e_tot - ref)

