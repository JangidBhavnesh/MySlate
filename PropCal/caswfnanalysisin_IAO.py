#!/usr/bin/env python
import numpy as np
from functools import reduce
from pyscf import gto, scf, lo
from pyscf import mcscf
from pyscf.csf_fci import csf_solver

'''
Objective: CAS pop analysis with IAO basis,
which is "supposed" to be robust than meta-lowdin one.
'''

x = .63
mol = gto.M(atom=[['C', (0, 0, 0)],
                  ['H', (x ,  x,  x)],
                  ['H', (-x, -x,  x)],
                  ['H', (-x,  x, -x)],
                  ['H', ( x, -x, -x)]],
            basis='ccpvtz',
            verbose=3)

mf = scf.RHF(mol)
mf.kernel()

mc = mcscf.CASSCF(mf, 8, 8)
mc.fcisolver = csf_solver(mol, smult=1)
mc.kernel()

def analysis(mc):
   '''
   Analyze the results of the CAS calculation in IAO basis
   which is comparatively robust.
   '''
   mol = mc._scf.mol
   mulliken_pop = mc._scf.mulliken_pop
   ovlp = mc._scf.get_ovlp()
   ncas = mc.ncas
   ncore = mc.ncore
   mo_coeff = mc.mo_coeff
   mo_cas = mo_coeff[:, ncore:ncore+ncas]
   mo_core = mo_coeff[:, :ncore]
   fcisolver = mc.fcisolver

    # Construct IAOs and orthogonalize it.
   ivos = lo.iao.iao(mol, np.hstack((mo_core, mo_cas)))
   ivos = lo.vec_lowdin(ivos, ovlp)
   ivoovlp = ovlp @ ivos

    # Construct the RDMs and convert it to same basis.
   dm = fcisolver.make_rdm1(mc.ci, mc.ncas, mc.nelecas)
   dm = reduce(np.dot, (mo_cas, dm, mo_cas.conj().T))
   dm = reduce(np.dot, (ivoovlp.conj().T, dm, ivoovlp))

    # Construct the core-dm
   coredm = 2 * mo_core @ mo_core.conj().T
   coredm = reduce(np.dot, (ivoovlp.conj().T, coredm, ivoovlp))

    # Stitch them together
   dm += coredm

    # Sanity check
   assert(abs(dm.trace() - mol.nelectron) < 1e-10)

    # Construct a dummy mol and pass in the density matrix
   pmol = mol.copy()
   pmol.build(False, False, basis='minao')
   mulliken_pop(pmol, dm, s=np.eye(pmol.nao_nr()))
   return dm, ivos

analysis(mc)
