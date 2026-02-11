import numpy as np
from pyscf import gto, scf


def get_vector_coup_coeffs(spin, norb, nelec):
    '''
    args:
        spin: float 
            total spin on the frag
        norb: int
            number of open-shell spatial orbitals
        nelec: int
            number of open-shell electrons
    returns:
        a, b: vector coupling coefficients for SAHF
    '''
    denom = (norb**2 - 1)*nelec**2
    a = norb/denom * (norb * nelec * (nelec - 1) 
                      + 0.5 * nelec * (nelec - 4) + 2.0 * spin * (spin + 1.0))
    b = (norb**2 / denom) * ((2.0 * nelec / norb) * (nelec - 1) 
                              + (nelec * (nelec - 4) / norb) + 4.0 * spin * (spin + 1.0))
    return a, b


def get_mo_occ(nmo, ncore, nopenlst, neleclst):
    '''
    args:
        nmo: int
            number of spatial orbitals
        ncore: int
            number of closed-shell orbitals
        nopenlst: list of int (nfrag,)
            list of open-shell orbital on each frag
        neleclst: list of int (nfrag,)
            list of number of electrons on each frag
    returns:
        mo_occ: list (nmo,)
            orbital occupation numbers for SAHF
    '''
    mo_occ = np.zeros(nmo)
    mo_occ[:ncore] = 2.0
    start = ncore
    for nopen, nelec in zip(nopenlst, neleclst):
        frac = float(nelec) / float(nopen)
        mo_occ[start:start + nopen] = frac
        start += nopen
    return mo_occ


def make_rdm1(mo_coeff, ncore, nopenlst, neleclst):
    """
    Construct the 1-RDM using mo_occ.
    """
    nmo = mo_coeff.shape[1]
    mo_occ = get_mo_occ(nmo, ncore, nopenlst, neleclst)

    dm1 = mo_coeff[:, :ncore] @ np.diag(mo_occ[:ncore]) @ mo_coeff[:, :ncore].conj().T

    dm1_open = np.zeros((nmo, nmo), dtype=mo_coeff.dtype)
    start = ncore
    for nopen in nopenlst:
        mo_slice = slice(start, start + nopen)
        dm1_open += (
            mo_coeff[:, mo_slice]
            @ np.diag(mo_occ[mo_slice])
            @ mo_coeff[:, mo_slice].conj().T
        )
        start += nopen
    return dm1, dm1_open


def possible_spins_from_config(norb, nelec, globalspin, tol=1e-12):
    assert norb >= 1
    assert 0 < nelec <= 2 * norb
    assert globalspin >= 0

    n_unpaired = min(nelec, 2 * norb - nelec)
    smax = 0.5 * n_unpaired
    smin = 0.5 * (n_unpaired % 2)   # 0.0 if even, 0.5 if odd
    assert smin in (0.0, 0.5)

    # Allowed spins are smin, smin+1, ..., smax
    n_terms = int(round(smax - smin)) + 1
    rawspins = [round(smin + k, 10) for k in range(n_terms)]  # ascending

    # Keep spins <= globalspin (with tolerance)
    feasible = [s for s in rawspins if s <= globalspin + tol]
    if not feasible:
        return rawspins, min(rawspins)  # No feasible spins, return smallest one

    # Your intent was: pick S as large as possible but not exceeding globalspin
    best_s = max(feasible)

    assert best_s in rawspins
    return rawspins, best_s


class SAHF(scf.hf.RHF):
    def __init__(self, mol, ncore, nopenlst, neleclst, spinlst, **kwargs):
        super().__init__(mol, **kwargs)
        self.ncore = int(ncore)
        self.nopenlst = list(nopenlst)
        self.neleclst = list(neleclst)
        self.globalspin = abs(mol.spin) / 2.0
        if spinlst is None:
            spinlst = [possible_spins_from_config(norb, nelec, self.globalspin, tol=1e-12)[0] 
                       for norb, nelec in zip(self.nopenlst, self.neleclst)]
        else:
            self.spinlst = list(spinlst)
    
    def get_mo_occ(self, ncore, nopenlst, neleclst, mo_coeff=None):
        if mo_coeff is None:
            nmo = self.mol.nao_nr()
        else:
            nmo = mo_coeff.shape[1]
        return get_mo_occ(nmo, ncore=ncore, nopenlst=nopenlst, neleclst=neleclst)

    def get_occ(self, mo_energy=None, mo_coeff=None):
        # Make SCF use your fractional occupations
        return self.get_mo_occ(self.ncore, self.nopenlst, self.neleclst, mo_coeff=self.mo_coeff)

    def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        mol = mol or self.mol

        C = self.mo_coeff
        occ = self.get_mo_occ(self.ncore, self.nopenlst, self.neleclst, mo_coeff=C)

        # Build dm_core and total dm_open
        dm_core, dm_open_total = make_rdm1(C, self.ncore, self.nopenlst, self.neleclst)

        # Standard RHF veff from TOTAL density
        vj_core, vk_core = self.get_jk(mol, dm_core, hermi=hermi)
        vj_open, vk_open = self.get_jk(mol, dm_open_total, hermi=hermi)
        veff_std = (vj_core + vj_open) - 0.5 * (vk_core + vk_open)

        # Now add SAHF corrections shell-by-shell ONLY to intra-shell blocks
        nao = C.shape[0]
        delta_ao = np.zeros((nao, nao), dtype=C.dtype)

        start = self.ncore
        for (nopen, nelec, spin_r) in zip(self.nopenlst, self.neleclst, self.spinlst):
            mo_slice = slice(start, start + nopen)

            # shell density in AO (built consistently with occ)
            dm_shell = (
                C[:, mo_slice]
                @ np.diag(occ[mo_slice])
                @ C[:, mo_slice].conj().T
            )

            # J/K from THIS SHELL only
            vj_r, vk_r = self.get_jk(mol, dm_shell, hermi=hermi)

            # SAHF coeffs for this shell: (m=nopen, N=nelec)
            a, b = get_vector_coup_coeffs(spin_r, nopen, nelec)

            # project to this shell MO block
            C_r = C[:, mo_slice]
            Jrr = C_r.T @ vj_r @ C_r
            Krr = C_r.T @ vk_r @ C_r

            delta_block = (a - 1.0) * Jrr - 0.5 * (b - 1.0) * Krr
            delta_ao += C_r @ delta_block @ C_r.T

            start += nopen

        veff = veff_std + delta_ao
        return veff