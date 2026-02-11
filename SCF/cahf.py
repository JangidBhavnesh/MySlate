import numpy as np
from pyscf import gto, scf



# Ref: M.C. Zerner, IJQC, XXXV, 567-575, 1989

def _get_vector_coup_coeffs_local(norb, nelec):
    '''
    args:
        spin: float 
            total spin on the frag
        norb: int
            number of open-shell spatial orbitals
        nelec: int
            number of open-shell electrons
    returns:
        a, b: vector coupling coefficients for CAHF
    '''
    a = b = 2*norb*(nelec-1) / (nelec*(2*norb-1))
    return a, b

def get_vector_coup_coeffs(norblst, neleclst):
    nop = len(norblst) + 1 # 1 for close-shell
    alstdiag = np.zeros(nop)
    blstdiag = np.zeros(nop)
    alstdiag[0] = 1.0
    blstdiag[0] = 1.0
    for i, (norb, nelec) in enumerate(zip(norblst, neleclst), start=1):
        a, b = _get_vector_coup_coeffs_local(norb, nelec)
        alstdiag[i] = a
        blstdiag[i] = b
    
    alst = np.outer(np.ones(nop), np.ones(nop))
    blst = alst.copy()

    for i in range(nop):
        alst[i, i] = alstdiag[i]
        blst[i, i] = blstdiag[i]
    return alst, blst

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
            orbital occupation numbers for CAHF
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


class CAHF(scf.hf.RHF):
    '''
    Configuration-Averaged Hartree-Fock (CAHF) for open-shell systems with multiple open shells.
    '''
    def __init__(self, mol, ncore, nopenlst, neleclst, spinlst, **kwargs):
        super().__init__(mol, **kwargs)
        self.ncore = int(ncore)
        self.nopenlst = list(nopenlst)
        self.neleclst = list(neleclst)
        
    def get_mo_occ(self, mo_energy, ncore, nopenlst, neleclst):
        nmo = len(mo_energy)
        return get_mo_occ(nmo, ncore=ncore, nopenlst=nopenlst, neleclst=neleclst)

    def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
        mol = mol or self.mol
        ncore = self.ncore
        nopenlst = self.nopenlst
        neleclst = self.neleclst
        mo_coeff = self.mo_coeff
        mo_occ = self.get_mo_occ(self.mo_energy, self.ncore, self.nopenlst, self.neleclst)

        # Build dm_core and total dm_open
        dm_core, dm_open_total = make_rdm1(mo_coeff, self.ncore, self.nopenlst, self.neleclst)

        # Standard RHF veff from TOTAL density
        vj_core, vk_core = self.get_jk(mol, dm_core, hermi=hermi)
        vj_open, vk_open = self.get_jk(mol, dm_open_total, hermi=hermi)
        veff_std = (vj_core + vj_open) - 0.5 * (vk_core + vk_open)

        # Now add SAHF corrections shell-by-shell ONLY to intra-shell blocks
        nao = mo_coeff.shape[0]
        delta_ao = np.zeros((nao, nao), dtype=mo_coeff.dtype)

        start = ncore
        for (nopen, nelec, spin_r) in zip(nopenlst, neleclst, self.spinlst):
            mo_slice = slice(start, start + nopen)

            # shell density in AO (built consistently with occ)
            dm_shell = (
                mo_coeff[:, mo_slice]
                @ np.diag(mo_occ[mo_slice])
                @ mo_coeff[:, mo_slice].conj().T
            )

            # J/K from THIS SHELL only
            vj_r, vk_r = self.get_jk(mol, dm_shell, hermi=hermi)

            # SAHF coeffs for this shell: (m=nopen, N=nelec)
            a, b = get_vector_coup_coeffs(spin_r, nopen, nelec)

            # project to this shell MO block
            C_r = mo_coeff[:, mo_slice]
            Jrr = C_r.T @ vj_r @ C_r
            Krr = C_r.T @ vk_r @ C_r

            delta_block = (a - 1.0) * Jrr - 0.5 * (b - 1.0) * Krr
            delta_ao += C_r @ delta_block @ C_r.T

            start += nopen

        veff = veff_std + delta_ao
        return veff

    
    def ecore(self, mol, ncore, mo_coeff):    
        dmcore = mo_coeff[:, :ncore] @ mo_coeff[:, :ncore].conj().T * 2.0
        vj, vk = self.get_jk(mol, dmcore, hermi=1)
        h1core = self.get_hcore()
        veffcore = vj - 0.5 * vk
        h1core += veffcore
        ecore = np.einsum('ij,ji', dmcore, h1core).real
        return ecore, veffcore
    
    def energy_elec(self, mol, ncore, nopenlst, neleclst, mo_coeff):
        mo_occ = self.get_mo_occ(self.mo_energy, ncore, nopenlst, neleclst)

        ecore, veffcore = self.ecore(mol, ncore, mo_coeff)

    
                                                                
        h1 = self.get_hcore()

        

        nocc = ncore + sum(nopenlst)
        openslice = slice(ncore, nocc)
        h1mo = mo_coeff[:, openslice].T @ h1 @ mo_coeff[:, openslice]
        eopen = 0.0
        eopen += np.einsum('i,i->', mo_occ[openslice], np.diag(h1mo)).real

        dmopen = make_rdm1(mo_coeff, ncore, nopenlst, neleclst)[0]
        vj_open, vk_open = self.get_jk(mol, dmopen, hermi=1)
        vj_open = mo_coeff[:, openslice].T @ vj_open @ mo_coeff[:, openslice]
        vk_open = mo_coeff[:, openslice].T @ vk_open @ mo_coeff[:, openslice]
                                                                
        alst, blst = get_vector_coup_coeffs(nopenlst, neleclst)
        alst = alst[1:, 1:] # remove closed-shell row/col
        blst = blst[1:, 1:]

        for p in range(len(nopenlst)):
            for q in range(len(nopenlst)):
                a_pq = alst[p, q]
                b_pq = blst[p, q]
                h1pq = h1mo[p, q] + a_pq * vj_open[p, q] - 0.5 * b_pq * vk_open[p, q]
                eopen += mo_occ[openslice][p] * h1pq
        h1open = vj_open - 0.5 * vk_open
        eopen += np.einsum('ij,ji', dmopen, h1 + h1open).real
        
        # Last term of eq. 10
        veffcoremo = mo_coeff[:, :ncore].T @ veffcore @ mo_coeff[:, openslice]
        eopen += 0.5*np.einsum('p, ip->', mo_occ[openslice], veffcoremo).real
        return eopen
    

        