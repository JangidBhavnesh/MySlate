#!/bin/bash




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
