import numpy as np
from functools import reduce
from pyscf.mcpdft._dms import make_one_casdm1s as casdm1s
from mrh.my_pyscf.fci import csf_solver
from pyscf import fci, lib
from pyscf.fci import cistring

# Structure
'''
1. Calculates the Transition Dipole Moment
2. Calculate the Omega
3. Calculate the PRNTO
4. Calculate the M-Values for the given state
'''

'''
TO-DO
Make the Benchmark Case for each of them
'''

from pyscf.mcpdft._dms import make_one_casdm1s as casdm1s

def get_natorbocc(mc, state=0):
    dm = casdm1s(mc, mc.ci, state=state)
    DM0 = dm[0] + dm[1]
    natorbOcc = sorted(np.linalg.eigh(DM0)[0], reverse=True)
    return natorbOcc


# This is takend from fci-siso solver of hczhai
def make_trans_rdm1(dspin, cibra, ciket, norb, nelec_bra, nelec_ket):
    """
    One-particle transition density matrix between states
    with different spins.

    Args:
        dspin : str 'aa' or 'bb' or 'ab' or 'ba'
            the spin subscript of p, q operators
        cibra : np.ndarray((n_det_alpha, n_det_beta))
            ci vector for bra wavefunction
        ciket : np.ndarray((n_det_alpha, n_det_beta))
            ci vector for ket wavefunction
        norb : int
            number of orbitals
        nelec_bra : (int, int)
            numebr of alpha and beta electrons in bra state
        nelec_ket : (int, int)
            numebr of alpha and beta electrons in ket state

    Returns:
        rdm1 : np.ndarray((norb, norb))
            transition density matrix
    """
    nelabra, nelbbra = nelec_bra
    nelaket, nelbket = nelec_ket
    if dspin == 'ba':
        cond = nelabra == nelaket - 1 and nelbbra == nelbket + 1
    elif dspin == 'ab':
        cond = nelabra == nelaket + 1 and nelbbra == nelbket - 1
    elif dspin == 'aa':
        cond = nelabra == nelaket and nelbbra == nelbket and nelabra > 0
    else:
        cond = nelabra == nelaket and nelbbra == nelbket and nelbbra > 0
    if not cond:
        return np.array(0)
    nabra = fci.cistring.num_strings(norb, nelabra)
    nbbra = fci.cistring.num_strings(norb, nelbbra)
    naket = fci.cistring.num_strings(norb, nelaket)
    nbket = fci.cistring.num_strings(norb, nelbket)
    cibra = cibra.reshape(nabra, nbbra)
    ciket = ciket.reshape(naket, nbket)
    lidxbra = fci.cistring.gen_des_str_index(range(norb),
                                             nelabra if dspin[0] == 'a' else nelbbra)
    if dspin[1] == 'a':
        lidxket = fci.cistring.gen_des_str_index(range(norb), nelaket)
        naketd = fci.cistring.num_strings(norb, nelaket - 1)
        t1 = np.zeros((norb, naketd, nbket))
        for str0 in range(naket):
            for _, i, str1, sign in lidxket[str0]:
                t1[i, str1, :] += sign * ciket[str0, :]
    else:
        lidxket = fci.cistring.gen_des_str_index(range(norb), nelbket)
        nbketd = fci.cistring.num_strings(norb, nelbket - 1)
        t1 = np.zeros((norb, naket, nbketd))
        for str0 in range(nbket):
            for _, i, str1, sign in lidxket[str0]:
                t1[i, :, str1] += sign * ciket[:, str0]
        if nelaket % 2 == 1:
            t1 = -t1
    if dspin[0] == 'a':
        lidxbra = fci.cistring.gen_des_str_index(range(norb), nelabra)
        nabrad = fci.cistring.num_strings(norb, nelabra - 1)
        t2 = np.zeros((norb, nabrad, nbbra))
        for str0 in range(nabra):
            for _, i, str1, sign in lidxbra[str0]:
                t2[i, str1, :] += sign * cibra[str0, :]
    else:
        lidxbra = fci.cistring.gen_des_str_index(range(norb), nelbbra)
        nbbrad = fci.cistring.num_strings(norb, nelbbra - 1)
        t2 = np.zeros((norb, nabra, nbbrad))
        for str0 in range(nbbra):
            for _, i, str1, sign in lidxbra[str0]:
                t2[i, :, str1] += sign * cibra[:, str0]
        if nelabra % 2 == 1:
            t2 = -t2
    rdm1 = np.tensordot(t1, t2, axes=((1, 2), (1, 2)))
    return rdm1



class ExcitedStateAnalysis:
    '''
    Excited-State Analysis
    '''

    def __init__(self, mc, ss):
        self.mc = mc
        if hasattr(mc, 'e_mcscf'):
            self.e_states = mc.e_mcscf
        else:
            self.e_states = mc.e_states

        self.nroots=len(self.e_states)
        assert self.nroots == len(ss)
        self.ss = ss


    def calculateM(self, natorbOcc):

        LUMO = sorted([num for num in natorbOcc if num < 0.5])
        SOMO = sorted([num for num in natorbOcc if 0.5 <= num <= 1.5])
        HOMO = sorted([num for num in natorbOcc if num > 1.5])

        if not HOMO:
            HOMO.append(0)
        if not LUMO:
            LUMO.append(0)

        m = 2 - HOMO[0] + LUMO[-1]

        m += sum(abs(n - 1) for n in SOMO)

        return np.round(0.5 * m, decimals=4)

    def onePDM(self, state=1, DeltaS=0):
        '''
        Caching the one-pdm so that it can be easily used for the
        remaining calculations.
        '''
        mc = self.mc

        assert state < self.nroots

        if DeltaS == 0: # S-S Transition, #TODO Check it for any DeltaS=0, T-T, Q-Q ..
            dmalpha = make_trans_rdm1('aa', mc.ci[state], mc.ci[0], mc.ncas, mc.nelecas, mc.nelecas).T
            dmbeta  = make_trans_rdm1('bb', mc.ci[state], mc.ci[0], mc.ncas, mc.nelecas, mc.nelecas).T
        elif DeltaS == 1: # Only tested for the S ground state
            nelecket = mc.nelecas
            nelecbra_alpha = (nelecket[0]+1, nelecket[1]-1)
            nelecbra_beta  = (nelecket[0]-1, nelecket[1]+1)
            dmalpha = -1. * np.sqrt(0.5) * make_trans_rdm1('ab', mc.ci[state], mc.ci[0], mc.ncas, nelecbra_alpha, mc.nelecas).T
            dmbeta  = np.sqrt(0.5) * make_trans_rdm1('ba', mc.ci[state], mc.ci[0], mc.ncas, nelecbra_beta, mc.nelecas).T
        else:
            raise NotImplementedError

        return (dmalpha, dmbeta)

    def get_TDM(self, state=1, DeltaS=0, TDM=None):
        '''
        Transition Dipole Moment
        '''
        assert state < self.nroots

        mc = self.mc
        e_states=self.e_states

        mol = mc._scf.mol
        mc = self.mc
        charges = mol.atom_charges()
        coords = mol.atom_coords()
        nuc_charge_center = np.einsum('z,zx->x', charges, coords) / charges.sum()
        mol.set_common_orig_(nuc_charge_center)
        dip_ints = mol.intor('cint1e_r_sph', comp=3)

        # TDM in mo basis
        if TDM is None:
            TDM = self.onePDM(state=state, DeltaS=DeltaS)
            TDM = TDM[0] + TDM[1]

        # TDM in ao basis
        orbcas = mc.mo_coeff[:,mc.ncore:mc.ncore+mc.ncas]
        TDM_ao = reduce(np.dot, (orbcas, TDM, orbcas.T))

        oscStrength = np.sum(np.square(np.abs(np.einsum('xij,ji->x', dip_ints, TDM_ao))))
        oscStrength *= (2/3 * (e_states[state] - e_states[0]))
        return oscStrength



    def get_Omega(self, state=1, DeltaS=0, TDM=None):
        '''
        Squared Frob. norm of Transition Density Matrix
        '''
        mc = self.mc
        assert state < self.nroots
        # TDM in mo basis
        if TDM is None:
            TDM = self.onePDM(state=state, DeltaS=DeltaS)
            TDM = TDM[0] + TDM[1]
        return np.linalg.norm(TDM, 'fro')**2


    def get_PRNTOs(self, state=1, DeltaS=0, TDM=None):
        '''
        Participation ration NTOs
        '''
        mc = self.mc
        assert state < self.nroots
        # TDM in mo basis
        if TDM is None:
            TDM = self.onePDM(state=state, DeltaS=DeltaS)
            TDM = TDM[0] + TDM[1]

        Nmat = np.dot(TDM.T, TDM)
        eigval = np.linalg.svd(Nmat)[1]
        PRNTO = (np.sum(eigval) ** 2) / np.sum(np.square(eigval))

        return eigval, PRNTO

    def kernel(self):
        '''
        Now Combine Above Three in one function
        '''
        mol = self.mc._scf.mol
        mc = self.mc
        e_states = self.e_states
        ss = self.ss
        nroots = self.nroots

        TransitionDipoleMoment={}
        PRNTO = {}
        NTOVal = {}
        DVal = {}
        Omega={}
        MValues={}

        # Get the M-Value for the ground state
        MValues[(0)] = self.calculateM(get_natorbocc(mc, state=0))

        for i in range(1, nroots):
            DeltaS = ss[i] - ss[0]
            MValues[(i)] = self.calculateM(get_natorbocc(mc, state=i))
            TDM = self.onePDM(state=i, DeltaS=DeltaS)
            TDM = TDM[0] + TDM[1]
            Omega[(0, i)] = self.get_Omega(state=i, DeltaS=DeltaS, TDM=TDM)
            eigval, PRNTO[(0, i)] = self.get_PRNTOs(state=i, DeltaS=DeltaS, TDM=TDM)
            NTOVal[(0, i)] = eigval
            DVal[(0,i)] = 1 - np.sum(0.5 * eigval)

            if DeltaS == 0:
                TransitionDipoleMoment[(0, i)] = self.get_TDM(state=i, DeltaS=DeltaS, TDM=TDM)
            elif DeltaS == 1:
                TransitionDipoleMoment[(0, i)] = 'spin-forbidden transition'
            else:
                raise NotImplementedError

        print("\nOscillator Strengths")
        print(f'{"Transition":<15} {"Value":<10}')
        for keys in TransitionDipoleMoment:
            print(keys,'\t\t', TransitionDipoleMoment[keys])

        print("\nOmega Values")
        print(f'{"Transition":<15} {"Value":<10}')
        for keys in Omega:
            print(keys,'\t\t', Omega[keys])
            
        print("\nD-Values")
        print(f'{"Transition":<15} {"Value":<10}')
        for keys in DVal:
            print(keys,'\t\t', DVal[keys])

        print("\nPR-NTO Values")
        print(f'{"Transition":<15} {"Value":<10}')
        for keys in PRNTO:
            print(keys,'\t\t', PRNTO[keys])

        print("\nM-Values")
        print(f'{"State":<15} {"M-Value":<10}')
        for keys in MValues:
            print(keys,'\t\t', MValues[keys])

        return TransitionDipoleMoment, Omega, PRNTO, MValues


import sys
from pyscf import gto, scf, tools, dft, lib, mcscf, mcpdft

if __name__ == "__main__":
    mol = gto.M()
    mol.verbose=4
    mol.atom='''
    O    0.000000    0.000000    0.117790
    H    0.000000    0.755453   -0.471161
    H    0.000000   -0.755453   -0.471161'''
    mol.basis='CC-PVDZ'
    mol.symmetry=False
    mol.max_memory=100000
    mol.spin=0
    mol.build()

    mf = scf.ROHF(mol).newton()
    mf.run()

    nroots = 3
    weights = np.ones(nroots) / nroots
    solver1 = csf_solver(mol, smult=1)
    solver1.nroots = 2
    solver1.spin=0
    solver2 = csf_solver(mol, smult=3)
    solver2.nroots = 1
    solver2.spin=2


    mc = mcpdft.CASSCF(mf,'tPBE', 8, 6)
    mc.conv_tol = 1e-8
    mc.fcisolver.conv_tol = 1e-9
    mc.state_average_mix_([solver1, ], weights)
    mc.max_cycle_macro=100
    mc.kernel()
    
    ExcitedStateAnalysis(mc,[0, 0, 1]).kernel()
