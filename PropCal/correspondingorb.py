from pyscf import gto, scf
from functools import reduce
import numpy as np
from pyscf.mcscf import avas

'''
In this example, I am trying to construct the corresponding orbitals
for a UHF calculation of a triplet oxygen molecule.

Corresponding orbitals are a single set of MOs costructed from alpha, and beta
spin orbitals.
'''
mol = gto.M(atom='O 0 0 0', 
        basis='def2-SVP',
        spin=2,
        charge=0,
        verbose=4)
mol.build()

# Perform the UHF
mf = scf.UHF(mol)
mf.kernel()

# See the alpha and beta MO's are not orthogonal
def _check_orthonormality(alphamo, betamo, ovlp, orthothresh=1e-8):
    '''
    Check the orthogonality of alpha, beta MO coeff
    S_{\alpha, \beta} = C_{\alpha}^{T} . S_{AO} . C_{\beta}
    orthonormal = max(1 - S_{ii}) < orthothresh
    '''
    alpha_beta_ovlp = reduce(np.dot, (alphamo.conj().T, ovlp, betamo))
    # If they are orthonormal then this diagonal values will be all one.
    orthonormal = np.allclose(np.diag(alpha_beta_ovlp), 1, atol=orthothresh)
    return orthonormal

def _construct_corresponding_orbitals(alphamo, betamo, ovlp):
    '''
    Basically use the SVD to simultaneously transform both alpha and beta
    set of MO to have high overlap.
    '''
    alpha_beta_ovlp = reduce(np.dot, (alphamo.conj().T, ovlp, betamo))
    u, singval, v = np.linalg.svd(alpha_beta_ovlp)
    # Construct the corresponding orbitals
    alphamo = alphamo @ u
    betamo = betamo @ v.T
    return alphamo, betamo

alphamo = mf.mo_coeff[0]
betamo = mf.mo_coeff[1]
ovlp = mf.get_ovlp()

orthonormal = _check_orthonormality(mf.mo_coeff[0], mf.mo_coeff[1], mf.get_ovlp())
print("UHF alpha, beta MO coeff are orthonormal:", orthonormal)
alphamo, betamo = _construct_corresponding_orbitals(alphamo, betamo, ovlp)
orthonormal = _check_orthonormality(alphamo, betamo, ovlp)
print("UHF corresponding orbitals are orthonormal:", orthonormal)

# How does AVAS looks
avas.kernel(mf, ['O 2p'], minao=mol.basis)

# with corresponding orbitals; basically you have rotated alpha and beta to 
# have very high overlap, hence the corresponding fock won't be diagonal and hence I will be taking alpha_mo_energy
# as the mo_energy however the occupation number will remain unchanged.

# TODO: see how can you incorporate the 'corresponding orbitals' for the avas.

# Note the orthonormal orbitals doesn't mean the canonical orbital, hence mo_energy which is diagonal 
# elements of the Fock in canonical basis might not be well defined.

# Lowdin, meta-lowdin are orthogonalization methods, means they make orthonormal AO orbitals: Atom like character
# hence localized orbitals. They do not consider the MO coefficients. On the other hand Boys, PM and other specific
# approaches localizes the corresponding mo_coeffs.



