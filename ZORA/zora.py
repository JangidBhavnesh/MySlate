

# Author: Bhavnesh Jangid

from pyscf import lib, scf

def zora_model_potential(mol, c=lib.param.LIGHT_SPEED):
    '''
    Compute the ZORA model potential for a given molecule.
    '''

    return mol.intor_symmetric("int1e_zora_model")

def get_hcore(mol):
    '''
    Get the core Hamiltonian for the ZORA scalar relativistic effects.
    '''
    if not mol.build:
        mol.build()
    
    # kin energy + nuclear attraction
    h_kin = mol.intor_symmetric("int1e_kin")
    h_nuc = mol.intor_symmetric("int1e_nuc")

    # Now compute: 
    # V_model = V_en + V_C_model + V_Xalpha_model + V_VWN_model
    h_zora_corr = zora_model_potential(mol)

    hcore = h_kin + h_nuc + h_zora_corr

    return hcore
