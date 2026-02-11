#!/bin/bash

import numpy as np
import ctypes
from pyscf import lib
from pyscf.fci import cistring
from pyscf.fci.addons import _unpack_nelec


def generate_rdm2_from_rdm1(rdm1):
    rdm2 = (np.einsum('pq,rs->pqrs', rdm1.conj().T, rdm1, optimize=True) - \
            0.5 * np.einsum('pr,qs->pqrs', rdm1, rdm1, optimize=True))
    return rdm2

def generate_rdm2s_from_rdm1s(rdm1s):
    dm1a, dm1b = rdm1s
    dm1a = dm1a.conj().T
    dm1b = dm1b.conj().T
    dm2aa = (np.einsum('pq,rs->pqrs', dm1a, dm1a, optimize=True)
        - np.einsum('pr,qs->pqrs', dm1a, dm1a, optimize=True))

    dm2bb = (np.einsum('pq,rs->pqrs', dm1b, dm1b, optimize=True)
        - np.einsum('pr,qs->pqrs', dm1b, dm1b, optimize=True))

    dm2ab = np.einsum('pq,rs->pqrs', dm1a, dm1b, optimize=True)

    dm2ba = np.einsum('pq,rs->pqrs', dm1b, dm1a, optimize=True)

    return dm2aa, dm2bb, dm2ab, dm2ba


def make_rdm2s_real(fcivec, norb, nelec, link_indexa=None, link_indexb=None,
                    reorder=True):
    
    na, nb = nelec
    na_str = cistring.num_strings(norb, na)
    nb_str = cistring.num_strings(norb, nb)
    fcivec = np.asarray(fcivec).reshape(na_str, nb_str)
    link_indexa = cistring.gen_linkstr_index(range(norb), na)
    link_indexb = cistring.gen_linkstr_index(range(norb), nb)

    # Initializing the arrays:
    dtype = fcivec.dtype
    dm1a = np.zeros((norb, norb), dtype=dtype)
    dm1b = np.zeros((norb, norb), dtype=dtype)
    dm2aa = np.zeros((norb, norb, norb, norb), dtype=dtype)
    dm2bb = np.zeros((norb, norb, norb, norb), dtype=dtype)
    dm2ab = np.zeros((norb, norb, norb, norb), dtype=dtype)

    # alpha, alpha block of dm2
    for ia, tab in enumerate(link_indexa):
        t1a = np.zeros((norb, norb, nb_str), dtype=dtype)
        for p, i, ja, sign in tab:
            if sign == 0:
                break
            t1a[p, i, :] += sign * fcivec[ja, :]

        dm1a += np.einsum("B,qpB->pq", fcivec[ia, :].conj(), t1a, optimize=True)
        dm2aa += np.einsum("qpB,srB->pqsr", t1a.conj(), t1a, optimize=True)

    # beta, beta block of dm2
    for ib, tab in enumerate(link_indexb):
        t1b = np.zeros((norb, norb, na_str), dtype=dtype)
        for p, q, ja, sign in tab:
            if sign == 0:
                break
            t1b[q, p, :] += sign * fcivec[:, ja]
        dm1b += np.einsum("B,qpB->pq", fcivec[:, ib].conj(), t1b, optimize=True)
        dm2bb += np.einsum("qpB,srB->pqsr", t1b.conj(), t1b, optimize=True)

    # alpha, beta block of dm2
    beta_tabs = []
    for ib, tabb in enumerate(link_indexb):
        ops = []
        for r, s, jb, sgn_b in tabb:
            if sgn_b == 0:
                break
            ops.append((r, s, jb, sgn_b))
        beta_tabs.append(ops)

    for ia, taba in enumerate(link_indexa):
        Ta = np.zeros((norb, norb, nb_str), dtype=dtype)
        for p, q, ja, sgn_a in taba:
            if sgn_a == 0:
                break
            Ta[q, p, :] += sgn_a * fcivec[ja, :]
        cbra_row = fcivec[ia, :].conj()

        for ib, ops in enumerate(beta_tabs):
            cbra = cbra_row[ib]
            if cbra == 0:
                continue
            for r, s, jb, sgn_b in ops:
                dm2ab[:, :, s, r] += cbra * sgn_b * Ta[:, :, jb]

    # Reorder the dm2s, also hermitize it.
    if reorder:
        for k in range(norb):
            dm2aa[:, k, k, :] -= dm1a.T
            dm2bb[:, k, k, :] -= dm1b.T

        dm2aa = 0.5 * (dm2aa + dm2aa.transpose(2, 3, 0, 1))
        dm2bb = 0.5 * (dm2bb + dm2bb.transpose(2, 3, 0, 1))

    return (dm1a, dm1b), (dm2aa, dm2ab, dm2bb)

def make_rdm12s_cplx(fcivec, norb, nelec, link_index=None, reorder=True):
    
    fcivec /= np.linalg.norm(fcivec)
    na, nb = nelec
    na_str = cistring.num_strings(norb, na)
    nb_str = cistring.num_strings(norb, nb)
    fcivec = np.asarray(fcivec).reshape(na_str, nb_str)
    if link_index is None:
        link_indexa = cistring.gen_linkstr_index(range(norb), na)
        link_indexb = cistring.gen_linkstr_index(range(norb), nb)

    # Initializing the arrays:
    dtype = fcivec.dtype
    dm1a = np.zeros((norb, norb), dtype=dtype)
    dm1b = np.zeros((norb, norb), dtype=dtype)
    dm2aa = np.zeros((norb, norb, norb, norb), dtype=dtype)
    dm2bb = np.zeros((norb, norb, norb, norb), dtype=dtype)
    dm2ab = np.zeros((norb, norb, norb, norb), dtype=dtype)

    # alpha, alpha block of dm2
    for ia, tab in enumerate(link_indexa):
        t1a = np.zeros((norb, norb, nb_str), dtype=dtype)
        for p, q, ja, sign in tab:
            if sign == 0:
                continue
            t1a[q, p, :] += sign * fcivec[ja, :]
        dm1a += np.einsum("B,qpB->pq", fcivec[ia, :].conj(), t1a, optimize=True)
        dm2aa += np.einsum("qpB,srB->pqsr", t1a.conj(), t1a, optimize=True)

    # beta, beta block of dm2
    for ib, tab in enumerate(link_indexb):
        t1b = np.zeros((norb, norb, na_str), dtype=dtype)
        for p, q, ja, sign in tab:
            if sign == 0:
                continue
            t1b[q, p, :] += sign * fcivec[:, ja]
        dm1b += np.einsum("B,qpB->pq", fcivec[:, ib].conj(), t1b, optimize=True)
        dm2bb += np.einsum("qpB,srB->pqsr", t1b.conj(), t1b, optimize=True)

    # alpha, beta block of dm2
    beta_tabs = []
    for ib, tabb in enumerate(link_indexb):
        ops = []
        for r, s, jb, sgn_b in tabb:
            if sgn_b == 0:
                break
            ops.append((r, s, jb, sgn_b))
        beta_tabs.append(ops)

    for ia, taba in enumerate(link_indexa):
        Ta = np.zeros((norb, norb, nb_str), dtype=dtype)
        for p, q, ja, sgn_a in taba:
            if sgn_a == 0:
                break
            Ta[q, p, :] += sgn_a * fcivec[ja, :]
        cbra_row = fcivec[ia, :].conj()

        for ib, ops in enumerate(beta_tabs):
            cbra = cbra_row[ib]
            if cbra == 0:
                continue
            for r, s, jb, sgn_b in ops:
                dm2ab[:, :, s, r] += cbra * sgn_b * Ta[:, :, jb]

    # def reorder_ph_to_pp(dm1, Gamma):
    #     norb = dm1.shape[0]
    #     Gamma = Gamma.transpose(0, 2, 3, 1).conj() #.copy()
    #     for r in range(norb):
    #         Gamma[:, r, :, r] -= dm1.conj().T
    #     return Gamma

    def reorder_ph_to_pp(dm1, Gamma):
        norb = dm1.shape[0]
        Gamma = Gamma.transpose(0, 2, 1, 3).conj() #.copy()
        for r in range(norb):
            Gamma[:, r, r, :] -= dm1.conj().T
        return Gamma
    
    reorder = True
    if reorder:
        dm2aa = reorder_ph_to_pp(dm1a, dm2aa)
        dm2bb = reorder_ph_to_pp(dm1b, dm2bb)
        assert np.max(np.abs(dm2aa - dm2aa.conj().transpose(2,3,0,1))) < 1e-8
        assert np.max(np.abs(dm2bb - dm2bb.conj().transpose(2,3,0,1))) < 1e-8
    
    # dm1a_from_dm2aa =  np.einsum("prrs->ps", dm2aa, optimize=True) / (na - 1)
    # dm1b_from_dm2bb =  np.einsum("prrs->ps", dm2bb, optimize=True) / (nb - 1)
    dm1a_from_dm2aa =  np.einsum("pqrq->pr", dm2aa, optimize=True) / (na - 1)
    dm1b_from_dm2bb =  np.einsum("pqrq->pr", dm2bb, optimize=True) / (nb - 1)
    assert np.max(np.abs(dm1a_from_dm2aa - dm1a.conj().T)) < 1e-8, "1-RDM a diff: {}".format(np.max(np.abs(dm1a_from_dm2aa - dm1a.conj().T)))
    assert np.max(np.abs(dm1b_from_dm2bb - dm1b.conj().T)) < 1e-8, "1-RDM b diff: {}".format(np.max(np.abs(dm1b_from_dm2bb - dm1b.conj().T)))

    rdm1 = dm1a + dm1b
    # dm2aa_pqrs = dm2aa.conj().transpose(0, 3, 1, 2)
    # dm2bb_pqrs = dm2bb.conj().transpose(0, 3, 1, 2)
    dm2aa_pqrs = dm2aa.transpose(0, 2, 1, 3).conj()
    dm2bb_pqrs = dm2bb.transpose(0, 2, 1, 3).conj()
    print(np.einsum("ppqq->", dm2aa_pqrs))
    print(np.einsum("ppqq->", dm2bb_pqrs))
    dm2ba = dm2ab.conj().transpose(1,0,3,2)
    rdm2 = dm2aa_pqrs + dm2bb_pqrs + dm2ab + dm2ba

    rdm2 = 0.5*(rdm2 + rdm2.conj().transpose(1,0,3,2))
    return rdm1, rdm2, (dm1a, dm1b, dm2aa, dm2bb, dm2ab, dm2ab.conj().transpose(1,0,3,2))


