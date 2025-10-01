import numpy as np

'''
Compute the single orbital entropy
Ref: Chem. Phys. 323, 519–531, 2006
'''

def comp_sing_orb_entro(ci, ncas, nelecas):
    '''
    Compute the single orbital entropy for a given CASCI/CASSCF object.
    S_i = - Trace(rho_i log rho_i)
    where rho_i is the one-orbital reduced density matrix for orbital i.
    Args:
        ci : FCI wavefunction
        ncas : number of active orbitals
        nelecas : number of active electrons
    Returns:
        S : (ncas,) ndarray
            single orbital entropies
    '''
    from pyscf.fci import direct_spin1 as fcisolver
    dm1s, dm2s = fcisolver.make_rdm12s(ci, ncas, nelecas)

    na = np.diag(dm1s[0])
    nb = np.diag(dm1s[1])
    idx = np.arange(ncas)
    nab = np.real(dm2s[1][idx, idx, idx, idx])

    p0 = 1.0 - na - nb + nab
    pa = na - nab
    pb = nb - nab
    p2 = nab

    probs = np.stack([p0, pa, pb, p2], axis=1)

    # Normalize the probabilities
    probs = np.clip(probs, 0.0, 1.0)
    probs /= np.maximum(probs.sum(axis=1, keepdims=True),  1e-15)

    # Compute the entropy, also handling the case when p = 0, np.log(0) will cause problems
    S = np.array([
        -np.dot(probs[i], np.log(probs[i], 
            out=np.zeros_like(probs[i], dtype=float), where=(probs[i] > 0)))
        for i in range(ncas)])
    return S


if __name__ == '__main__':
    # Example usage
    from pyscf import gto, scf, mcscf

    mol = gto.M(
            atom='''N 0 0 0; N 0 0 1.1''',
            basis = 'CC-PVDZ',
            max_memory=10000)

    mf = scf.RHF(mol)
    mf.kernel()

    from pyscf.mcscf import avas

    mo_coeff = avas.kernel(mf, ['N 2p'], minao=mol.basis)[2]

    mc = mcscf.CASSCF(mf, 6, 6)
    mc.natorb = True
    mc.kernel(mo_coeff)

    S = comp_sing_orb_entro(mc.ci, mc.ncas, mc.nelecas)
    
    '''
    Note that the ordering of orbitals is the same as that of mycas.natorb, i.e., natural orbitals.
    Even if the natorb option is not used, then also the entropies are in the order of natural orbitals.
    '''
    print('Single orbital entropies:', S)
    
    # Single orbital entropies: [0.09437726 0.21871964 0.21871963 0.21854354 0.21854355 0.09488992]
    # Calculated From the QCMaquis + PySCF interface: See below for input file:
    

    '''
    from pyscf import gto, scf, mcscf
    from scine_qcmaquis import DMRGSolver


    mol = gto.M(
            atom='N 0 0 0; N 0 0 1.1',
            basis = 'CC-PVDZ',
            verbose = 4,
            max_memory=10000)

    mf = scf.RHF(mol)
    mf.kernel()

    from pyscf.mcscf import avas

    mo_coeff = avas.kernel(mf, ['N 2p'], minao=mol.basis)[2]

    mc = mcscf.CASSCF(mf, 6, 6)
    mc.fcisolver = DMRGSolver(mol)
    mc.fcisolver.parameters.set_entropies()
    mc.natorb = True
    mc.kernel(mo_coeff)

    s1, s2, mut_inf = mc.fcisolver.get_entropies()

    print('Single orbital entropies:', s1)
    '''



