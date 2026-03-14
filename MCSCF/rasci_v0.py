import numpy as np
from scipy import special
from pyscf.fci import direct_spin1
from pyscf.fci import cistring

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

def gen_ras_spin_sectors(ras_info):
    '''
    Construct various possible determinant sectors based on ras_constraints.
    In the limit of the CAS, there would be one sector each for the alpha and beta spin.
    args:
        ras_info: dict
            stored the RAS active space information
    returns:
       link_indexa, link_indexb: tuple of lists
            Each list contains the sectors for alpha and beta spin respectively.
            Each sector is a dictionary with occupation pattern information and the 
            number of determinants in that sector 
    '''
    nras1, nras2, nras3 = ras_info['norb']
    neleca, nelecb = ras_info['nelec']

    def _comb(n, k):
        '''
        Wrapper to compute the combination
        # Note: here exact=True, will return the output in integer format.
        '''
        return special.comb(n, k, exact=True)
    
    def _gen_one_spin_sectors(nelec_spin, spin_label):
        '''
        For a given number of nelectron, construct all possible determinant
        sector which can have (n1, n2, n3) occupation possibilities. Where
        n1, n2, n3 are the occupation in ras1, ras2, ras3 respectively and follows
        the ras constraints.
        Note: these can be store more compactly, but I am starting with this.
        Later, based on determinant storage in PySCF We can just store
        (occupation_pattern, ndet)
        '''
        sectors = []
        sec_id = 0
        shift = 0
        # TODO: Write this in the list comprehension.
        s0, e0 = max(0, nelec_spin - nras2 - nras3), min(nras1, nelec_spin) + 1
        for n1 in range(s0, e0):
            for n2 in range(max(0, nelec_spin - n1 - nras3), min(nras2, nelec_spin - n1) + 1):
                n3 = nelec_spin - n1 - n2
                if 0 <= n3 <= nras3:
                    nstr = _comb(nras1, n1) * _comb(nras2, n2) * _comb(nras3, n3)
                    sec_id += 1
                    sectors.append({'id': sec_id, 'spin': spin_label, 'occ': (n1, n2, n3), 
                                    'nelec': nelec_spin, 'nstr': nstr, 'shift': shift})
                    shift += nstr
        return tuple(sectors)

    link_indexa = _gen_one_spin_sectors(neleca, 'alpha')
    link_indexb = _gen_one_spin_sectors(nelecb, 'beta')
    return link_indexa, link_indexb

def gen_ras_strings(link_indexa, link_indexb, ras_info):
    """
    Generate alpha and beta strings for each RAS sector using PySCF cistring.
    """
    nras1, nras2, nras3 = ras_info['norb']
    norb = nras1 + nras2 + nras3

    ras1_orbs = list(range(0, nras1))
    ras2_orbs = list(range(nras1, nras1 + nras2))
    ras3_orbs = list(range(nras1 + nras2, norb))

    def _combine_sector_strings(strs1, strs2, strs3):
        s1 = np.asarray(strs1, dtype=np.int64)
        s2 = np.asarray(strs2, dtype=np.int64)
        s3 = np.asarray(strs3, dtype=np.int64)
        s12 = (s1[:, None] | s2[None, :]).reshape(-1)
        out = (s12[:, None] | s3[None, :]).reshape(-1)
        s1 = s2 = s3 = s12 = None
        return tuple(map(int, out))

    def _gen_strings_for_sector(sector):
        n1, n2, n3 = sector['occ']
        strs1 = cistring.make_strings(ras1_orbs, n1)
        strs2 = cistring.make_strings(ras2_orbs, n2)
        strs3 = cistring.make_strings(ras3_orbs, n3)
        out = _combine_sector_strings(strs1, strs2, strs3)
        addr_map = {s: i for i, s in enumerate(out)}
        sec = dict(sector)
        sec['strings'] = out
        sec['addr_map'] = addr_map
        sec['nstr'] = len(out)
        return sec

    link_indexa_out = tuple(_gen_strings_for_sector(sec) for sec in link_indexa)
    link_indexb_out = tuple(_gen_strings_for_sector(sec) for sec in link_indexb)
    return link_indexa_out, link_indexb_out

def bitstring_to_occ_list(bitstr, norb):
    return [p for p in range(norb) if (bitstr >> p) & 1]

def make_ras_sector_pairs(link_indexa, link_indexb, ras_info):
    """
    Return the valid alpha-beta sector-id pairs for a RASCI space.

    Returns
    -------
    sector_pairs : tuple
        Tuple of valid sector-id pairs:
        ((alpha_id, beta_id), ...)
    """
    nras1 = ras_info['norb'][0]
    nmaxh = ras_info['nmaxh']
    nmaxp = ras_info['nmaxp']
    sector_pairs = []
    for sec_a in link_indexa:
        na1, _, na3 = sec_a['occ']
        for sec_b in link_indexb:
            nb1, _, nb3 = sec_b['occ']
            holes = 2 * nras1 - (na1 + nb1)
            particles = na3 + nb3
            if holes > nmaxh: continue
            if particles > nmaxp: continue
            sector_pairs.append((sec_a['id'], sec_b['id']))
    assert len(sector_pairs) >= 0, "No valid sector, there is bug in the code."
    return tuple(sector_pairs)

def count_ras_determinants_from_pairs(link_indexa, link_indexb, sector_pairs):
    '''
    Count the total number of determinants in RAS active space:
    '''
    alpha_nstr = {sec['id']: sec['nstr'] for sec in link_indexa}
    beta_nstr  = {sec['id']: sec['nstr'] for sec in link_indexb}
    ndet = 0
    for aid, bid in sector_pairs:
        ndet += alpha_nstr[aid] * beta_nstr[bid]
    return ndet

def make_ras_block_layout(link_indexa, link_indexb, sector_pairs):
    alpha_by_id = {sec['id']: sec for sec in link_indexa}
    beta_by_id  = {sec['id']: sec for sec in link_indexb}

    blocks = []
    pair_to_block = {}
    offset = 0

    for iblk, (aid, bid) in enumerate(sector_pairs):
        sec_a = alpha_by_id[aid]
        sec_b = beta_by_id[bid]

        na = sec_a['nstr']
        nb = sec_b['nstr']
        dim = na * nb

        blk = {
            'index': iblk,
            'pair': (aid, bid),
            'alpha_id': aid,
            'beta_id': bid,
            'alpha_occ': sec_a['occ'],
            'beta_occ': sec_b['occ'],
            'na': na,
            'nb': nb,
            'dim': dim,
            'offset': offset,
            'slice': slice(offset, offset + dim),
        }
        blocks.append(blk)
        pair_to_block[(aid, bid)] = iblk
        offset += dim

    layout = {
        'alpha_by_id': alpha_by_id,
        'beta_by_id': beta_by_id,
        'blocks': tuple(blocks),
        'pair_to_block': pair_to_block,
        'ndet': offset,
    }
    return layout

if __name__ == "__main__":
    from pyscf import gto

    mol = gto.Mole()
    mol.atom = "Kr 0 0 0"
    mol.basis = "CC-PVDZ"
    mol.build()

    RASINFOs = [
        # ras(mol, norb_ras=(12, 4, 3), nelec=30, nmaxh=2, nmaxp=2, spin=0),
        # ras(mol, norb_ras=(2, 2, 1), nelec=4, nmaxh=1, nmaxp=1, spin=0),
        ras(mol, norb_ras=(0, 4, 0), nelec=4, nmaxh=0, nmaxp=0, spin=0)
    ]

    for ras_info in RASINFOs:
        # print("RAS Orbitals Info:", ras_info["norb"])
        # print("RAS Electrons Info:", ras_info["nelec"])
        # print("RAS Max Holes:", ras_info["nmaxh"])
        # print("RAS Max Particles:", ras_info["nmaxp"])
        # print("RAS Spin:", ras_info["spin"])
        link_indexa_info, link_indexb_info = gen_ras_spin_sectors(ras_info)
        link_indexa, link_indexb = gen_ras_strings(link_indexa_info, link_indexb_info, ras_info)

        sector_pair = make_ras_sector_pairs(link_indexa, link_indexb, ras_info)
        # print("Alpha sectors:")
        # for sec in link_indexa:
        #     print("sector:", sec['occ'], "nstr:", sec['nstr'])
        #     for s in sec['strings']:
        #         print("  ", s, bitstring_to_occ_list(s, sum(ras_info['norb'])))

        # ndet = count_ras_determinants_from_pairs(link_indexa, link_indexb, sector_pair)
        # print("Total number of determinants: ", ndet)
        print(make_ras_block_layout(link_indexa, link_indexb, sector_pair)['alpha_by_id'])