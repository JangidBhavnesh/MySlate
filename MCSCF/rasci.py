import numpy as np
from pyscf.fci import direct_spin1

_unpack_nelec = direct_spin1._unpack_nelec

def ras(mol, norb_ras, nelec, nmaxh, nmaxp, spin=0):
    '''
    Process the RAS input:
    args:
        mol: instance of gto.Mole
            molecule object
        norb_ras: tuple (list) of length 3
            number of spatial orbitals in ras1, ras2, ras3: (nras1, nras2, nras3).
        nelec: int / tuple (nalpha, nbeta)
            total number of active electrons (nactel) (combining all ras subspaces).
        nmaxh:
            maximum number of holes allowed in ras1 (max_holes).
        nmaxp:
            maximum number of electrons allowed in ras3 (max_particles).
        spin:
            total spin (2S) of the active space.
    return
            ras_info: dict
                A dictionary containing the processed RAS information:
                - norb: (nras1, nras2, nras3)
                - nelec: (nalpha, nbeta)
                - nmaxh: maximum holes in ras1
                - nmaxp: maximum electrons in ras3
                - spin: total spin (2S)
    '''
    tot_elec = mol.nelectron

    assert isinstance(norb_ras, (tuple, list)) and len(norb_ras) == 3, \
        "norb_ras must be a tuple/list of length 3: (nras1, nras2, nras3)"

    nras1, nras2, nras3 = norb_ras
    norb = nras1 + nras2 + nras3
    if isinstance(nelec, int) or (isinstance(nelec, (tuple, list)) and len(nelec) == 2):
        neleca, nelecb = _unpack_nelec(nelec, spin)
    else:
        raise ValueError("nelec must be either an int or a tuple/list of length 2: (nalpha, nbeta)")
    
    ncore = tot_elec - (neleca + nelecb)

    assert neleca - nelecb == spin
    assert 0 <= neleca <= norb
    assert 0 <= nelecb <= norb
    assert (neleca + nelecb) <= 2 * norb, \
        "Total number of active electrons cannot exceed total number of active orbitals."
    assert nras1 >= 0 and nras2 >= 0 and nras3 >= 0
    assert norb > 0 and neleca+nelecb > 0    
    assert nmaxh >=0 and nmaxh <= 2 * nras1
    assert nmaxp >=0 and nmaxp <= 2 * nras3
    assert ncore >= 0 and ncore % 2 == 0
    assert (neleca + nelecb) >= 2 * nras1 - nmaxh
    assert (neleca + nelecb) <= 2 * nras1 + 2 * nras2 + nmaxp
    # Now after all this check:
    ras_info = {
        'norb': (nras1, nras2, nras3),
        'nelec': (neleca, nelecb),
        'nmaxh': nmaxh,
        'nmaxp': nmaxp,
        'spin': spin,
    }

    return ras_info

if __name__ == "__main__":
    from pyscf import gto

    mol = gto.Mole()
    mol.atom = "Kr 0 0 0"
    mol.basis = "CC-PVDZ"
    mol.build()

    ras_info = ras(mol, norb_ras=(12, 4, 3), nelec=30, nmaxh=2, nmaxp=2, spin=0)

    print("RAS Orbitals Info:", ras_info["norb"])
    print("RAS Electrons Info:", ras_info["nelec"])
    print("RAS Max Holes:", ras_info["nmaxh"])
    print("RAS Max Particles:", ras_info["nmaxp"])
    print("RAS Spin:", ras_info["spin"])
