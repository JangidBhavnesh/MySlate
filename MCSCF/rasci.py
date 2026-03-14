import numpy as np
from dataclasses import dataclass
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

@dataclass
class RASSector:
    id: int
    occ: tuple
    strings: tuple
    addr_map: dict
    shift: int

    @property
    def nstr(self):
        return len(self.strings)

@dataclass
class RASBlock:
    alpha_id: int
    beta_id: int
    offset: int
    na: int
    nb: int

    @property
    def dim(self):
        return self.na * self.nb

    @property
    def pair(self):
        return (self.alpha_id, self.beta_id)

    @property
    def slice(self):
        return slice(self.offset, self.offset + self.dim)

class RASStringSpace:
    '''
    Store the RAS sector and block information for a determinant-based RASCI basis.
    Overall, the RAS wave function would be constructed via the union of all of these 
    block via appropriate couplings.

    Let me define the terminology first:
    -----------------
    Sector: a spin-resolved occupation class. (separately for
            alpha and beta strings). More than one sector per spin based on RAS constraints.
            For one spin sector, it is labeled by an occupation pattern occ = (n1, n2, n3)
            Here:
                n1: no. of electron in ras1
                n2: no. of electron in ras2
                n3: no. of electron in ras3

            Objective is to generate all determinant strings belonging to that spin sector 
            and store them together.
    Block:
        Coupling of one alpha sector and one beta sector. Generated on the basis of
        combined alpha/beta occupations satisfy the full RAS constraints.
            1. nmaxh = 2*nras1 - (na1 + nb1) <= nmaxh
            2. nmaxp = na3 + nb3 <= nmaxp 
        Each block is a rectangular product space. (na x nb) 
        Here:
            na: no of alpha-strings in that sector of alpha spin
            nb: no of alpha-strings in that sector of beta spin

    Stored Attributes
    -----------------
    ras_info : dict
        Processed RAS input information, typically containing
            'norb'  : (nras1, nras2, nras3)
            'nelec' : (neleca, nelecb)
            'nmaxh' : maximum number of holes allowed in RAS1
            'nmaxp' : maximum number of electrons allowed in RAS3
            'spin'  : 2 * (neleca - nelecb)
        Here:
        nras1, nras2, nras3 : int
            Number of spatial orbitals in RAS1, RAS2, and RAS3.
        neleca, nelecb : int
            Number of alpha and beta electrons in the active space.
        norb : int (nras1 + nras2 + nras3)
            Total number of active spatial orbitals:
        RAS constraints:
        nmaxh : int
            maximum holes in RAS1
        nmaxp : int
            maximum electrons in RAS3

    alpha_sectors : tuple of dict
        All possible alpha-spin sectors. Each entry stores information such as:
            'id'       : sector id
            'spin'     : 'alpha'
            'occ'      : (na1, na2, na3)
            'nelec'    : neleca
            'nstr'     : number of alpha strings in this sector
            'shift'    : offset if alpha sectors are concatenated
            'strings'  : tuple of alpha determinant bitstrings
            'addr_map' : mapping {bitstring: local_index_in_sector}

    beta_sectors : tuple of dict
        Same as alpha_sectors, but for beta-spin strings.

    blocks : tuple of dict
        Valid alpha-beta sector pairings. Each block corresponds to one valid CI
        rectangle and typically stores:
            'index'     : block index
            'pair'      : (alpha_sector_id, beta_sector_id)
            'alpha_id'  : alpha sector id
            'beta_id'   : beta sector id
            'alpha_occ' : alpha occupation pattern
            'beta_occ'  : beta occupation pattern
            'na'        : number of alpha strings in the alpha sector
            'nb'        : number of beta strings in the beta sector
            'dim'       : block dimension = na * nb
            'offset'    : starting offset in the flattened CI vector
            'slice'     : Python slice selecting this block
        Here:
        alpha_by_id : dict
            Lookup dictionary mapping alpha sector id -> alpha sector dictionary.
        beta_by_id : dict
            Lookup dictionary mapping beta sector id -> beta sector dictionary.
        pair_to_block : dict
            Mapping
                (alpha_sector_id, beta_sector_id) -> block_index
            used to quickly locate a target block during Hamiltonian contractions.
        ndet : int
            Total number of RAS determinants, i.e. total CI dimension:
                ndet = sum(block['dim'] for block in blocks)

    CI Vector Layout
    ----------------
    The full RASCI coefficient vector is stored as one flattened 1D vector of
    length ndet. Each valid block occupies one contiguous segment. For a block:

        blk = blocks[k]

    the corresponding CI coefficients are obtained as

        fcivec[blk['slice']].reshape(blk['na'], blk['nb'])

    where rows correspond to alpha strings in that alpha sector and columns
    correspond to beta strings in that beta sector.

    Role in the RASCI implementation
    --------------------------------
    This class is a basis/layout container. It does not yet perform operator
    contractions itself, but it provides all information needed by later routines
    such as:
        - contract_1e
        - contract_2e
        - make_hdiag
        - kernel

    In particular, it defines:
        1. which spin sectors exist,
        2. which determinant strings belong to each sector,
        3. which alpha-beta sector pairs are valid,
        4. how the full CI vector is partitioned into sector-pair blocks.
    '''
    def __init__(self, ras_info):
        self.ras_info = ras_info
        self.nras1, self.nras2, self.nras3 = ras_info['norb']
        self.neleca, self.nelecb = ras_info['nelec']
        self.nmaxh = ras_info['nmaxh']
        self.nmaxp = ras_info['nmaxp']
        self.norb = sum(ras_info['norb'])

        self.alpha_sectors = self._build_spin_sectors(self.neleca)
        self.beta_sectors = self._build_spin_sectors(self.nelecb)

        self.blocks = self._build_blocks()
        self.ndet = sum(blk.dim for blk in self.blocks)

        self.alpha_by_id = {i: sec for i, sec in enumerate(self.alpha_sectors)}
        self.beta_by_id = {i: sec for i, sec in enumerate(self.beta_sectors)}
        self.pair_to_block = {blk.pair: i for i, blk in enumerate(self.blocks)}

    def _comb(self, n, k):
        return special.comb(n, k, exact=True)

    def _combine_sector_strings(self, strs1, strs2, strs3):
        s1 = np.asarray(strs1, dtype=np.int64)
        s2 = np.asarray(strs2, dtype=np.int64)
        s3 = np.asarray(strs3, dtype=np.int64)
        s12 = (s1[:, None] | s2[None, :]).reshape(-1)
        out = (s12[:, None] | s3[None, :]).reshape(-1)
        return tuple(map(int, out))

    def _make_sector_strings(self, occ):
        n1, n2, n3 = occ
        ras1_orbs = list(range(0, self.nras1))
        ras2_orbs = list(range(self.nras1, self.nras1 + self.nras2))
        ras3_orbs = list(range(self.nras1 + self.nras2, self.norb))

        strs1 = cistring.make_strings(ras1_orbs, n1)
        strs2 = cistring.make_strings(ras2_orbs, n2)
        strs3 = cistring.make_strings(ras3_orbs, n3)

        out = self._combine_sector_strings(strs1, strs2, strs3)
        addr_map = {s: i for i, s in enumerate(out)}
        return out, addr_map

    def _build_spin_sectors(self, nelec_spin):
        sectors = []
        shift = 0
        s0 = max(0, nelec_spin - self.nras2 - self.nras3)
        e0 = min(self.nras1, nelec_spin) + 1
        sid = 0
        for n1 in range(s0, e0):
            for n2 in range(max(0, nelec_spin - n1 - self.nras3),
                            min(self.nras2, nelec_spin - n1) + 1):
                n3 = nelec_spin - n1 - n2
                if 0 <= n3 <= self.nras3:
                    strings, addr_map = self._make_sector_strings((n1, n2, n3))
                    sector = RASSector(id=sid, occ=(n1, n2, n3), strings=strings,
                                       addr_map=addr_map, shift=shift)
                    sectors.append(sector)
                    shift += len(strings)
                    sid += 1

        return tuple(sectors)

    def _pair_allowed(self, occ_a, occ_b):
        na1, _, na3 = occ_a
        nb1, _, nb3 = occ_b
        holes = 2 * self.nras1 - (na1 + nb1)
        particles = na3 + nb3
        return holes <= self.nmaxh and particles <= self.nmaxp

    def _build_blocks(self):
        blocks = []
        offset = 0
        for ia, sec_a in enumerate(self.alpha_sectors):
            for ib, sec_b in enumerate(self.beta_sectors):
                if self._pair_allowed(sec_a.occ, sec_b.occ):
                    blk = RASBlock(alpha_id=ia, beta_id=ib, offset=offset, na=sec_a.nstr,
                                    nb=sec_b.nstr)
                    blocks.append(blk)
                    offset += blk.dim
        return tuple(blocks)

def _occ_indices(bitstr, norb):
    return [p for p in range(norb) if (bitstr >> p) & 1]


def _excitation_sign(bitstr, q, p):
    if q == p:
        return 1
    if ((bitstr >> q) & 1) == 0:
        return 0
    if ((bitstr >> p) & 1) == 1:
        return 0

    lo, hi = sorted((p, q))
    mask = ((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1)
    n_between = (bitstr & mask).bit_count()
    return -1 if (n_between % 2) else 1


def _apply_single_excitation(bitstr, q, p):
    return bitstr ^ (1 << q) ^ (1 << p)


def _build_global_string_maps(space):
    alpha_string_map = {}
    for sec in space.alpha_sectors:
        sid = sec.id
        for ia, astr in enumerate(sec.strings):
            alpha_string_map[int(astr)] = (sid, ia)

    beta_string_map = {}
    for sec in space.beta_sectors:
        sid = sec.id
        for ib, bstr in enumerate(sec.strings):
            beta_string_map[int(bstr)] = (sid, ib)

    return alpha_string_map, beta_string_map


def contract_1e(f1e, fcivec, norb, nelec, link_index=None):
    if link_index is None:
        raise ValueError("For RASCI, link_index must be an instance of RASStringSpace.")

    space = link_index
    f1e = np.asarray(f1e)
    fcivec = np.asarray(fcivec)

    if f1e.shape != (norb, norb):
        raise ValueError(f"f1e must have shape ({norb}, {norb}), got {f1e.shape}")
    if fcivec.ndim != 1:
        raise ValueError("fcivec must be a 1D flattened CI vector.")
    if fcivec.size != space.ndet:
        raise ValueError(f"fcivec.size={fcivec.size}, expected {space.ndet}")

    ci1 = np.zeros_like(fcivec, dtype=np.result_type(fcivec.dtype, f1e.dtype))

    alpha_string_map, beta_string_map = _build_global_string_maps(space)

    src_blocks = [fcivec[blk.slice].reshape(blk.na, blk.nb) for blk in space.blocks]
    dst_blocks = [ci1[blk.slice].reshape(blk.na, blk.nb) for blk in space.blocks]

    for iblk, blk in enumerate(space.blocks):
        aid = blk.alpha_id
        bid = blk.beta_id

        sec_a = space.alpha_by_id[aid]
        sec_b = space.beta_by_id[bid]

        c_blk = src_blocks[iblk]
        out_blk = dst_blocks[iblk]

        alpha_strings = sec_a.strings
        beta_strings = sec_b.strings

        for ia, astr in enumerate(alpha_strings):
            astr = int(astr)
            occ_a = _occ_indices(astr, norb)

            diag_a = 0.0
            for q in occ_a:
                diag_a += f1e[q, q]
            if diag_a != 0:
                out_blk[ia, :] += diag_a * c_blk[ia, :]

            for q in occ_a:
                for p in range(norb):
                    if p == q:
                        continue
                    if (astr >> p) & 1:
                        continue

                    hpq = f1e[p, q]
                    if hpq == 0:
                        continue

                    sgn = _excitation_sign(astr, q, p)
                    if sgn == 0:
                        continue

                    new_astr = _apply_single_excitation(astr, q, p)
                    target = alpha_string_map.get(new_astr)
                    if target is None:
                        continue

                    target_aid, ja = target
                    tgt_blk_idx = space.pair_to_block.get((target_aid, bid))
                    if tgt_blk_idx is None:
                        continue

                    dst_blocks[tgt_blk_idx][ja, :] += sgn * hpq * c_blk[ia, :]

        for ib, bstr in enumerate(beta_strings):
            bstr = int(bstr)
            occ_b = _occ_indices(bstr, norb)

            diag_b = 0.0
            for q in occ_b:
                diag_b += f1e[q, q]
            if diag_b != 0:
                out_blk[:, ib] += diag_b * c_blk[:, ib]

            for q in occ_b:
                for p in range(norb):
                    if p == q:
                        continue
                    if (bstr >> p) & 1:
                        continue

                    hpq = f1e[p, q]
                    if hpq == 0:
                        continue

                    sgn = _excitation_sign(bstr, q, p)
                    if sgn == 0:
                        continue

                    new_bstr = _apply_single_excitation(bstr, q, p)
                    target = beta_string_map.get(new_bstr)
                    if target is None:
                        continue

                    target_bid, jb = target
                    tgt_blk_idx = space.pair_to_block.get((aid, target_bid))
                    if tgt_blk_idx is None:
                        continue

                    dst_blocks[tgt_blk_idx][:, jb] += sgn * hpq * c_blk[:, ib]

    return ci1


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
        f1 = np.random.rand(sum(ras_info["norb"]), sum(ras_info["norb"]))
        f1 = f1 + f1.T  # make it Hermitian
        f1e = f1
        
        space = RASStringSpace(ras_info)
        # print(f"Total RASStringSpace size: {space.__sizeof__() / (1024*1024):.2f} MB")
        fcivec = np.random.rand( space.ndet)  # dummy CI vector, size will be checked against space.ndet

        space = RASStringSpace(ras_info)
        ci1 = contract_1e(f1e, fcivec, sum(ras_info["norb"]), ras_info["nelec"], link_index=space)
