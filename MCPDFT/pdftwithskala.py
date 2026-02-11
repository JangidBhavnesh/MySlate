#!/bin/bash
from pyscf import gto, scf, dft, lib
from pyscf import mcscf, mcpdft
import numpy as np
from pyscf import ao2mo
from pyscf.mcpdft import _dms
from pyscf.mcpdft._dms import make_one_casdm1s, make_one_casdm2

logger = lib.logger
'''
Structure of the code:
Aim: Compute the on-top energy with the SKALA Functional for a given molecule.
1. Define the energy_ot
2. Write down the interface to skala repo
3. Write down the main-class to compute the total energy
4. Should I extend it to the excited states?
'''

def energy_mcscf_part(mc, casdm1s, casdm2, mo_coeff, lambda_par=0.0):
    energy_mcscf_part.__doc__ = mcpdft.mcpdft.energy_mcscf_part.__doc__

    dm1s = _dms.casdm1s_to_dm1s(mc, casdm1s, mo_coeff=mo_coeff)
    
    enuc = mc._scf.energy_nuc()
    hcore = mc._scf.get_hcore()
    dm1 = dm1s[0] + dm1s[1]

    if lambda_par >= 0:
        vj, vk = mc._scf.get_jk(dm=dm1s)
        vj = vj[0] + vj[1]
    else:
        vj = mc._scf.get_j(dm=dm1)
    
    ekin = np.tensordot(hcore, dm1)
    ecoul = 0.5 * np.tensordot(dm1, vj)

    if lambda_par >= 0:
        cascm2 = _dms.dm2_cumulant(casdm2, casdm1s)
        aeri = ao2mo.restore(1, mc.get_h2eff(mo_coeff), mc.ncas)
        e_coul = np.tensordot(aeri, cascm2, axes=4) / 2
        e_exc = -(np.tensordot(vk[0], dm1s[0]) + np.tensordot(vk[1], dm1s[1]))
        e_exc *= 0.5
        e_hyb = lambda_par * (e_coul + e_exc)
    else:
        e_hyb = 0.0
    
    e_mcwfn = enuc + ekin + ecoul + e_hyb

    return e_mcwfn

def energy_ot (casdm1s, casdm2, mo_coeff, ncore, max_memory=2000, hermi=1, lambda_par=0.0):
    energy_ot.__doc__ = mcpdft.otfnls.energy_ot.__doc__

    e_ot = 0.0
    
    nao = mo_coeff.shape[0]
    ncas = casdm2.shape[0]

    cascm2 = _dms.dm2_cumulant (casdm2, casdm1s)
    dm1s = _dms.casdm1s_to_dm1s (casdm1s, mo_coeff=mo_coeff, ncore=ncore,
                                 ncas=ncas)
    mo_cas = mo_coeff[:,ncore:ncore+ncas]

    # t0 = (logger.process_clock (), logger.perf_counter ())
    # make_rho = tuple (ni._gen_rho_evaluator (ot.mol, dm1s[i,:,:], hermi=hermi, with_lapl=False) for
    #     i in range(2))
    # for ao, mask, weight, _ in ni.block_loop (ot.mol, ot.grids, nao,
    #         dens_deriv, max_memory):
    #     rho = np.asarray ([m[0] (0, ao, mask, xctype) for m in make_rho])
    #     t0 = logger.timer (ot, 'untransformed density', *t0)
    #     Pi = get_ontop_pair_density (ot, rho, ao, cascm2, mo_cas,
    #         Pi_deriv, mask)
    #     t0 = logger.timer (ot, 'on-top pair density calculation', *t0)
    #     if rho.ndim == 2:
    #         rho = np.expand_dims (rho, 1)
    #         Pi = np.expand_dims (Pi, 0)
    #     e_ot += ot.eval_ot (rho, Pi, dderiv=0, weights=weight)[0].dot (weight)
    #     t0 = logger.timer (ot, 'on-top energy calculation', *t0)

    # For hybrid MC-PDFT
    e_ot *= (1-lambda_par)
    return e_ot

def compute_mcpdft_energy(mc, lambda_par=0.0, state=0, mo_coeff=None):
    '''
    Compute the total MC-PDFT energy using the SKALA functional.
    Note: this is hard coded for the SKALA functional and doesn't have functionalities of the 
    MC-PDFT module in PySCF.
    '''
    
    ncore = mc.ncore
    if mo_coeff is None:
        mo_coeff = mc.mo_coeff

    casdm1s = make_one_casdm1s(mc, mc.ci, state=state)
    casdm2 = make_one_casdm2(mc, mc.ci, state=state)

    e_mcwfn = energy_mcscf_part(mc, casdm1s, casdm2, mo_coeff, 
                                lambda_par=lambda_par)
    
    e_ot = energy_ot(casdm1s, casdm2, mo_coeff, ncore=ncore, 
                     lambda_par=lambda_par)
    e_total = e_mcwfn + e_ot
    return e_total