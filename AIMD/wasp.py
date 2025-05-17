import numpy as np
import h5py
import os
from ase.io import read
from pyscf import mcscf

RMSDTHRESH =  1e-5

'''
WASP: Weighted Active Space Protocol
Basically, if you have previously optimized mo_coeff, you are taking the average of them multiplied by weights
calculated from the RMSD of the structures from corresponding geometris and then finally you do the projection
of these mo_coeff.
'''

def wasp_storage(xyz, mo, chkfile='abcd.h5'):
    
    def get_geom_number(chkfile):
        with h5py.File(chkfile, 'r') as f:
            geomnumb = len(f.group)
        return geomnumb + 1

    if not os.path.isfile(chkfile):
        with h5py.File(chkfile, 'w'):
            pass

    with h5py.File(chkfile, 'a') as f:
        geom = get_geom_number(chkfile)
        # Storing the xyz and mo as datasets within the 
        # specified group (Each geometry is a group)
        if geom not in f:
            group = f.create_group(geom)
            group.create_dataset('xyz', data=xyz)
            group.create_dataset('mo', data=mo)
        
class wasp:
    '''
    Weighted Active Space Protocol
    '''
    def __init__(self, xyz, mo, chkfile='abcd.h5' ):
        self.xyzt = xyz
        self.mo = mo
        self.chkfile = chkfile
        
    def align_structures(self, atoms1, atoms2):
        '''
        Basically, I am aligning the atoms1 and atoms2 based on the center of mass
        args:
            atoms1: 
            atoms2:
        return
            atoms3:
        '''
        cent_mass1 = atoms1.get_center_of_mass()
        cent_mass2 = atoms2.get_center_of_mass()
        transvec = cent_mass1 - cent_mass2
        atoms2.translate(transvec)
        positions = atoms2.get_positions()
        return positions

    def cal_rmsd(self, xyz1, xyz2):
        '''
        Based on two XYZ, calculate the RMSD
        '''
        atoms1 = read(xyz1)
        atoms2 = read(xyz2)
        assert len(atoms1) == len(atoms2), "Structures must have the same number of atoms"
        pos1 = atoms1.get_positions()
        pos2 = self.align_structures(atoms1, atoms2)
        dis = np.sqrt(np.sum((pos1 - pos2) ** 2, axis=1))
        rmsd = np.sqrt(np.mean(dis ** 2))
        return rmsd

    def cal_weights(self, xyzs, xyzt):
        '''
        Based on the list of xyzs, find the weights
        Note: the xyz should be readble by ase.
        args:
            xyzs: list
                contains the xyz
            xyzt:
                contain the target geometry
        '''
        weights = {}
        for xyz in xyzs:
            d = self.cal_rmsd(xyz, xyzt)
            if d <= RMSDTHRESH:
                return {xyz: 1.0}
            weights[xyz] = 1.0 / d

        total = sum(weights.values())
        for xyz in weights:
            weights[xyz] /= total
        return weights

    def weighted_averaged_mo(self, xyzs, xyzt, mo):
        '''
        args:
            xyzs:
                contains the lst of xyzs
            xyzts
                contain the target xyz
        return
            mo:
        '''
        weights = self.cal_weights(xyzs, xyzt)
        weighted_mo = weights * mo
        return weighted_mo

    def read_xyz_mo(self, chkfile):
        with h5py.File(chkfile, 'r') as f:
            xyzs = [group['xyz'][()] for group in f.values() if 'xyz' in group and 'mo' in group]
            mos = [group['mo'][()] for group in f.values() if 'xyz' in group and 'mo' in group]
            assert len(xyzs) == len(mos), "Mismatched xyzs and mos"
            return xyzs, mos

    def kernel(self, mc, chkfile, savenewmo=True):
        xyz = mc._scf.mol.atom
        mo = mc.mo_coeff
        xyzs, mos = self.read_xyz_mo(chkfile)
        weighted_mo = self.weighted_averaged_mo(self, xyzs, xyz, mos)
        moprojected = mcscf.project_init_guess(mc, weighted_mo)

        if savenewmo:
            wasp_storage(xyz, mo, chkfile=chkfile)
        
        return moprojected

