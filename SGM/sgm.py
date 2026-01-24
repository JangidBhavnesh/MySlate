#!/bin/bash

import numpy as np
from pyscf.soscf.newton_ah import gen_g_hop_uhf

'''
Author: Bhavnesh Jangid <jangidbhavnesh@uchicago.edu>
'''

def gen_g_hop_rohf_sgm(mf, mo_coeff, mo_occ, fock_ao=None, h1e=None,
                       with_symmetry=True):
    '''
    Square Gradient Method for ROHF reference.
    The objective function for SGM requires the gradient and Hessian of the
    ROHF Lagrangian.
    args:
        mf : ROHF SCF object
            The mean-field object from which to derive the Fock matrix.
        mo_coeff : ndarray
            Molecular orbital coefficients.
        mo_occ : ndarray
            Molecular orbital occupation numbers.
        fock_ao : Fock object, optional
            Precomputed Fock matrix in AO basis. If None, it will be computed.
        h1e : ndarray, optional
            One-electron Hamiltonian in AO basis. Required if fock_ao is None.
        with_symmetry : bool, optional
            Whether to consider symmetry in the calculations. Default is True.
    returns:
        g_delta : ndarray
            Gradient of the ROHF Lagrangian in the SGM framework.
        hdiag_delta : ndarray
            Diagonal of the Hessian of the ROHF Lagrangian in the SGM framework
    '''

    if getattr(fock_ao, 'focka', None) is None:
        dm0 = mf.make_rdm1(mo_coeff, mo_occ)
        fock_ao = mf.get_fock(h1e, dm=dm0)

    focka_ao, fockb_ao = fock_ao.focka, fock_ao.fockb

    occidxa = mo_occ > 0
    occidxb = mo_occ == 2
    viridxa = ~occidxa
    viridxb = ~occidxb

    ug, uh_op, uh_diag = gen_g_hop_uhf(
        mf, (mo_coeff,)*2, (occidxa, occidxb),
        (focka_ao, fockb_ao), None, with_symmetry)

    nmo = mo_coeff.shape[-1]
    nocca = np.count_nonzero(occidxa)
    nvira = nmo - nocca

    uniq_var_a = viridxa[:, None] & occidxa
    uniq_var_b = viridxb[:, None] & occidxb
    uniq_ab    = uniq_var_a | uniq_var_b

    def sum_ab(x):
        x1 = np.zeros((nmo, nmo), dtype=x.dtype)
        x1[uniq_var_a]  = x[:nvira * nocca]
        x1[uniq_var_b] += x[nvira * nocca:]
        return x1[uniq_ab]

    def pack_rohf_to_uhf(x_rohf):
        x1 = np.zeros((nmo, nmo), dtype=x_rohf.dtype)
        x1[uniq_ab] = x_rohf
        xa = x1[uniq_var_a]
        xb = x1[uniq_var_b]
        return np.hstack((xa, xb))

    def h_op_rohf(x_rohf):
        x_uhf = pack_rohf_to_uhf(x_rohf)
        hx_uhf = uh_op(x_uhf)
        return sum_ab(hx_uhf)

    g_L     = sum_ab(ug)

    g_delta = 2.0 * h_op_rohf(g_L)

    Ca = mo_coeff
    # AO->MO: C^T F C
    Fa_mo = Ca.conj().T @ focka_ao @ Ca
    Fb_mo = Ca.conj().T @ fockb_ao @ Ca
    eps_a = np.real(np.diag(Fa_mo))
    eps_b = np.real(np.diag(Fb_mo))

    # Build per-parameter gaps for alpha and beta rotation sets
    # alpha vars: a in vir_a, i in occ_a
    a_idx_a, i_idx_a = np.where(uniq_var_a)
    gaps_a = eps_a[a_idx_a] - eps_a[i_idx_a]

    # beta vars: a in vir_b, i in occ_b
    a_idx_b, i_idx_b = np.where(uniq_var_b)
    gaps_b = eps_b[a_idx_b] - eps_b[i_idx_b]

    # Pack to ROHF-unique ordering (same order as sum_ab uses)
    # sum_ab fills uniq_var_a then adds uniq_var_b; uniq_ab extracts in its boolean order.
    # We emulate that boolean extraction order directly:
    hdiag_full = np.zeros((nmo, nmo))
    hdiag_full[uniq_var_a] = 8.0 * (gaps_a ** 2)
    hdiag_full[uniq_var_b] += 8.0 * (gaps_b ** 2)
    hdiag_delta = hdiag_full[uniq_ab].astype(g_L.real.dtype, copy=False)

    # This is to avoid zero division errors in SGM updates
    hdiag_delta = np.maximum(hdiag_delta, 1e-12)

    return g_delta, hdiag_delta


