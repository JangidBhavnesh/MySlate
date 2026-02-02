#!/usr/bin/env python
from pyscf import gto, scf, cc
from pyscf.fci.spin_op import spin_square_general
from pyscf.cc import uccsd_t_lambda, uccsd_t_rdm


'''
UCCSD(T) spin-squared expectation value
See ref. J. Chem. Phys. 101, 371–374 (1994), I learned that the expectation
value of S^2 for UCCSD(T) wavefunction can be computed from the one- and
two-particle density matrices in the same way as for FCI wavefunction.

Note: to compute the 1- and 2-RDMs for UCCSD(T), we need to first solve the
Lambda equations for UCCSD(T).
'''

mol = gto.Mole()
mol.atom = [
    ['O' , (0. , 0.     , 0.)],
    ['H' , (0. , -0.757 , 0.587)],
    ['H' , (0. , 0.757  , 0.587)]]

mol.basis = 'cc-pvdz'
mol.verbose = 4
mol.spin = 2
mol.build()

mf = scf.UHF(mol).run()

mycc = cc.CCSD(mf).run()

ss_uccsd = mycc.spin_square()

mycc.ccsd_t()


def spin_square(mycc):
    '''
    Spin-Squared expectation value for UCCSD(T) wavefunction
    '''
    mo_coeff = mycc.mo_coeff
    s = mycc._scf.get_ovlp()
    
    eris = mycc.ao2mo()
    conv, l1, l2 = uccsd_t_lambda.kernel(mycc, eris, mycc.t1, mycc.t2)
    print('Lambda convergence = ', conv)
    (dm1a, dm1b) = uccsd_t_rdm.make_rdm1(mycc, mycc.t1, mycc.t2, l1, l2, eris=eris)
    (dm2aa, dm2ab, dm2bb) = uccsd_t_rdm.make_rdm2(mycc, mycc.t1, mycc.t2, l1, l2, eris=eris)
    return spin_square_general(dm1a, dm1b, dm2aa, dm2ab, dm2bb, mo_coeff, s)

ss = spin_square(mycc)

print('UCCSD <S^2> = ', ss_uccsd[0])
print('UCCSD(T) <S^2> = ', ss[0])

# Is there a bug in UCCSD(T) Lambda or RDM code? I mean the UCCSD(T) <S^2> value should have less 
# contamination than UCCSD value.

# UCCSD <S^2> =  2.000095300323623
# UCCSD(T) <S^2> =  2.00161480190319
