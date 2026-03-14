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
    
    def build_ras_excitation_map(self, spin='alpha', with_id=True, compress=False):
        if spin == 'alpha':
            sectors = self.alpha_sectors
        elif spin == 'beta':
            sectors = self.beta_sectors
        else:
            raise ValueError("spin must be 'alpha' or 'beta'")

        norb = self.norb
        all_orbs = tuple(range(norb))

        ras1_orbs = tuple(range(0, self.nras1))
        ras2_orbs = tuple(range(self.nras1, self.nras1 + self.nras2))
        ras3_orbs = tuple(range(self.nras1 + self.nras2, self.norb))

        ras1_mask = 0
        for p in ras1_orbs:
            ras1_mask |= (1 << p)

        ras2_mask = 0
        for p in ras2_orbs:
            ras2_mask |= (1 << p)

        ras3_mask = 0
        for p in ras3_orbs:
            ras3_mask |= (1 << p)

        occ_to_sector = {sec.occ: sec for sec in sectors}

        def popcount(x):
            return int(x).bit_count()

        def is_occ(det, p):
            return (int(det) >> p) & 1

        def excite(det, a, i):
            det = int(det)
            if a == i:
                return det
            det ^= (1 << i)
            det ^= (1 << a)
            return det

        def cre_des_sign(det, a, i):
            det = int(det)
            if a == i:
                return 1
            nbelow_i = popcount(det & ((1 << i) - 1))
            sign = -1 if (nbelow_i % 2) else 1
            det_removed = det ^ (1 << i)
            nbelow_a = popcount(det_removed & ((1 << a) - 1))
            sign *= -1 if (nbelow_a % 2) else 1
            return sign

        def classify_occ(det):
            det = int(det)
            n1 = popcount(det & ras1_mask)
            n2 = popcount(det & ras2_mask)
            n3 = popcount(det & ras3_mask)
            return (n1, n2, n3)

        out = []

        for sec in sectors:
            rows_per_str = []

            for det in sec.strings:
                det = int(det)
                occs = [i for i in all_orbs if is_occ(det, i)]
                virs = [a for a in all_orbs if not is_occ(det, a)]

                links = []

                if with_id:
                    src_addr = sec.addr_map[det]
                    for i in occs:
                        links.append((i, i, src_addr, 1, sec.id))

                for i in occs:
                    for a in virs:
                        new_det = excite(det, a, i)
                        new_occ = classify_occ(new_det)

                        tgt_sec = occ_to_sector.get(new_occ)
                        if tgt_sec is None:
                            continue

                        tgt_addr = tgt_sec.addr_map.get(new_det)
                        if tgt_addr is None:
                            continue

                        sign = cre_des_sign(det, a, i)
                        links.append((a, i, tgt_addr, sign, tgt_sec.id))

                rows_per_str.append(tuple(links))

            if compress:
                out.append(tuple(rows_per_str))
            else:
                nstr = len(rows_per_str)
                nlink_max = max((len(x) for x in rows_per_str), default=0)
                arr = np.full((nstr, nlink_max, 5), -1, dtype=np.int32)
                for ip, links in enumerate(rows_per_str):
                    for ilink, row in enumerate(links):
                        arr[ip, ilink] = row
                out.append(arr)

        return tuple(out)
    

def block_view(vec, blk):
    return vec[blk.slice].reshape(blk.na, blk.nb)


def resolve_alpha_link(space, src_block, ib, link_row):
    a, i, target_addr, sign, target_sector_id = map(int, link_row)
    blk_idx = space.pair_to_block.get((target_sector_id, src_block.beta_id))
    if blk_idx is None:
        return None, target_addr, ib, sign, a, i
    return space.blocks[blk_idx], target_addr, ib, sign, a, i


def resolve_beta_link(space, src_block, ia, link_row):
    a, i, target_addr, sign, target_sector_id = map(int, link_row)
    blk_idx = space.pair_to_block.get((src_block.alpha_id, target_sector_id))
    if blk_idx is None:
        return None, ia, target_addr, sign, a, i
    return space.blocks[blk_idx], ia, target_addr, sign, a, i


def contract_1e(h1e, fcivec, space, alpha_link_index=None, beta_link_index=None):
    """
    RASCI analogue of PySCF's contract_1e.

    Apply the spin-summed one-electron operator

        H1 = sum_{pq} h1e[p,q] E_{pq}

    to a flattened RAS CI vector.

    Parameters
    ----------
    h1e : (norb, norb) ndarray
        One-electron Hamiltonian matrix.
    fcivec : (space.ndet,) ndarray
        Flattened CI vector over all valid RAS blocks.
    space : RASStringSpace
        RAS basis/layout container.
    alpha_link_index, beta_link_index : optional
        Precomputed excitation maps from
            space.build_ras_excitation_map('alpha', compress=True)
            space.build_ras_excitation_map('beta',  compress=True)

        If not provided, they are built internally.

    Returns
    -------
    ci1 : ndarray, shape same as fcivec
        Result of H1 |CI>.
    """
    h1e = np.asarray(h1e)
    fcivec = np.asarray(fcivec)

    if h1e.shape != (space.norb, space.norb):
        raise ValueError(f"h1e shape {h1e.shape} != ({space.norb}, {space.norb})")

    if fcivec.size != space.ndet:
        raise ValueError(f"fcivec size {fcivec.size} != space.ndet {space.ndet}")

    if alpha_link_index is None:
        alpha_link_index = space.build_ras_excitation_map('alpha', compress=True)

    if beta_link_index is None:
        beta_link_index = space.build_ras_excitation_map('beta', compress=True)

    dtype = np.result_type(h1e.dtype, fcivec.dtype)
    ci1 = np.zeros(space.ndet, dtype=dtype)

    # ------------------------------------------------------------
    # Alpha contribution: h[p,q] a_p^\dagger a_q
    # ------------------------------------------------------------
    for blk in space.blocks:
        ci0_blk = block_view(fcivec, blk)   # shape (na, nb)
        a_links_sec = alpha_link_index[blk.alpha_id]

        for ia in range(blk.na):
            links = a_links_sec[ia]

            for ib in range(blk.nb):
                c = ci0_blk[ia, ib]
                if c == 0:
                    continue

                for row in links:
                    tgt_block, ia_tgt, ib_tgt, sign, a, i = resolve_alpha_link(
                        space, blk, ib, row
                    )
                    if tgt_block is None:
                        continue

                    out_blk = block_view(ci1, tgt_block)
                    out_blk[ia_tgt, ib_tgt] += h1e[a, i] * sign * c

    # ------------------------------------------------------------
    # Beta contribution: h[p,q] b_p^\dagger b_q
    # ------------------------------------------------------------
    for blk in space.blocks:
        ci0_blk = block_view(fcivec, blk)   # shape (na, nb)
        b_links_sec = beta_link_index[blk.beta_id]

        for ib in range(blk.nb):
            links = b_links_sec[ib]

            for ia in range(blk.na):
                c = ci0_blk[ia, ib]
                if c == 0:
                    continue

                for row in links:
                    tgt_block, ia_tgt, ib_tgt, sign, a, i = resolve_beta_link(
                        space, blk, ia, row
                    )
                    if tgt_block is None:
                        continue

                    out_blk = block_view(ci1, tgt_block)
                    out_blk[ia_tgt, ib_tgt] += h1e[a, i] * sign * c

    return ci1



def build_first_excitation_intermediate(fcivec, space, alpha_link_index, beta_link_index):
    """
    Build blockwise intermediate

        t1[(alpha_id, beta_id)][r, s, ia, ib]

    corresponding to the action of one spin-summed excitation operator E_rs
    on the CI vector.

    This includes both alpha and beta single-excitation channels:
        E_rs = a_r^\dagger a_s + b_r^\dagger b_s
    """
    fcivec = np.asarray(fcivec)
    norb = space.norb
    dtype = fcivec.dtype

    t1 = {}

    # ----------------------------
    # Alpha first excitation
    # ----------------------------
    for blk in space.blocks:
        ci0_blk = block_view(fcivec, blk)
        a_links_sec = alpha_link_index[blk.alpha_id]

        for ia in range(blk.na):
            links = a_links_sec[ia]

            for ib in range(blk.nb):
                c = ci0_blk[ia, ib]
                if c == 0:
                    continue

                for row in links:
                    tgt_block, ia_tgt, ib_tgt, sign, r, s = resolve_alpha_link(space, blk, ib, row)
                    if tgt_block is None:
                        continue

                    key = tgt_block.pair
                    if key not in t1:
                        t1[key] = np.zeros((norb, norb, tgt_block.na, tgt_block.nb), dtype=dtype)

                    t1[key][r, s, ia_tgt, ib_tgt] += sign * c

    # ----------------------------
    # Beta first excitation
    # ----------------------------
    for blk in space.blocks:
        ci0_blk = block_view(fcivec, blk)
        b_links_sec = beta_link_index[blk.beta_id]

        for ib in range(blk.nb):
            links = b_links_sec[ib]

            for ia in range(blk.na):
                c = ci0_blk[ia, ib]
                if c == 0:
                    continue

                for row in links:
                    tgt_block, ia_tgt, ib_tgt, sign, r, s = resolve_beta_link(space, blk, ia, row)
                    if tgt_block is None:
                        continue

                    key = tgt_block.pair
                    if key not in t1:
                        t1[key] = np.zeros((norb, norb, tgt_block.na, tgt_block.nb), dtype=dtype)

                    t1[key][r, s, ia_tgt, ib_tgt] += sign * c

    return t1

def contract_intermediate_with_eri(eri, t1):
    """
    Given t1[key][r,s,ia,ib], build

        t2[key][p,q,ia,ib] = sum_{r,s} eri[p,q,r,s] * t1[key][r,s,ia,ib]
    """
    t2 = {}
    for key, arr in t1.items():
        # arr shape: (r, s, ia, ib)
        # output    : (p, q, ia, ib)
        t2[key] = np.einsum('pqrs,rsab->pqab', eri, arr, optimize=True)
    return t2

def scatter_second_excitation(t2, space, alpha_link_index, beta_link_index, dtype):
    """
    Apply the second spin-summed excitation operator E_pq to the contracted
    intermediate t2 and accumulate into the output CI vector.
    """
    ci1 = np.zeros(space.ndet, dtype=dtype)

    for pair, arr in t2.items():
        alpha_id, beta_id = pair
        src_block_idx = space.pair_to_block.get(pair)
        if src_block_idx is None:
            continue
        blk = space.blocks[src_block_idx]

        # ----------------------------------
        # Second excitation on alpha strings
        # ----------------------------------
        a_links_sec = alpha_link_index[alpha_id]
        for ia in range(blk.na):
            links = a_links_sec[ia]

            for ib in range(blk.nb):
                # arr[p,q,ia,ib]
                for row in links:
                    tgt_block, ia_tgt, ib_tgt, sign, p, q = resolve_alpha_link(space, blk, ib, row)
                    if tgt_block is None:
                        continue

                    out_blk = block_view(ci1, tgt_block)
                    out_blk[ia_tgt, ib_tgt] += sign * arr[p, q, ia, ib]

        # ----------------------------------
        # Second excitation on beta strings
        # ----------------------------------
        b_links_sec = beta_link_index[beta_id]
        for ib in range(blk.nb):
            links = b_links_sec[ib]

            for ia in range(blk.na):
                for row in links:
                    tgt_block, ia_tgt, ib_tgt, sign, p, q = resolve_beta_link(space, blk, ia, row)
                    if tgt_block is None:
                        continue

                    out_blk = block_view(ci1, tgt_block)
                    out_blk[ia_tgt, ib_tgt] += sign * arr[p, q, ia, ib]

    return ci1

def contract_2e(eri, fcivec, space, alpha_link_index=None, beta_link_index=None):
    """
    RASCI analogue of PySCF's contract_2e.

    Applies the effective operator

        sum_{pqrs} eri[p,q,r,s] E_pq E_rs

    to the flattened RAS CI vector.

    Parameters
    ----------
    eri : (norb,norb,norb,norb) ndarray
        Effective 4-index tensor. If you want PySCF-style total Hamiltonian
        action via contract_2e alone, this should be the tensor returned by
        absorb_h1e-style folding.
    fcivec : (space.ndet,) ndarray
        Flattened CI vector over all valid RAS blocks.
    space : RASStringSpace
    alpha_link_index, beta_link_index : optional
        Precomputed RAS excitation maps from
            space.build_ras_excitation_map('alpha', with_id=True, compress=True)
            space.build_ras_excitation_map('beta',  with_id=True, compress=True)

    Returns
    -------
    ci1 : ndarray
        Result of applying the effective two-body operator.
    """
    eri = np.asarray(eri)
    fcivec = np.asarray(fcivec)

    if eri.shape != (space.norb, space.norb, space.norb, space.norb):
        raise ValueError(
            f"eri shape {eri.shape} != ({space.norb}, {space.norb}, {space.norb}, {space.norb})"
        )
    if fcivec.size != space.ndet:
        raise ValueError(f"fcivec size {fcivec.size} != space.ndet {space.ndet}")

    if alpha_link_index is None:
        alpha_link_index = space.build_ras_excitation_map('alpha', with_id=True, compress=True)
    if beta_link_index is None:
        beta_link_index = space.build_ras_excitation_map('beta', with_id=True, compress=True)

    dtype = np.result_type(eri.dtype, fcivec.dtype)

    # Step 1: one excitation
    t1 = build_first_excitation_intermediate(fcivec, space, alpha_link_index, beta_link_index)

    # Step 2: contract with eri
    t2 = contract_intermediate_with_eri(eri, t1)

    # Step 3: second excitation
    ci1 = scatter_second_excitation(t2, space, alpha_link_index, beta_link_index, dtype)

    return ci1

#TODO: Link index generation for the RASCI Method:

if __name__ == "__main__":
    from pyscf import gto

    mol = gto.Mole()
    mol.atom = "Kr 0 0 0"
    mol.basis = "CC-PVDZ"
    mol.build()

    RASINFOs = [
        # ras(mol, norb_ras=(12, 4, 3), nelec=30, nmaxh=2, nmaxp=2, spin=0),
        # ras(mol, norb_ras=(2, 2, 1), nelec=4, nmaxh=1, nmaxp=1, spin=0),
        ras(mol, norb_ras=(0, 2, 0), nelec=2, nmaxh=0, nmaxp=0, spin=0)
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
        # alpha_link_index = space.build_ras_excitation_map('alpha')
        # beta_link_index  = space.build_ras_excitation_map('beta')

        # print(alpha_link_index)
        # print(beta_link_index)

        alpha_link_index = space.build_ras_excitation_map('alpha', compress=True)
        alpha_link = space.build_ras_excitation_map('alpha', compress=True)
        beta_link  = space.build_ras_excitation_map('beta',  compress=True)

        for sec in space.alpha_sectors:
            print("sector", sec.id, sec.occ)
            for ip, det in enumerate(sec.strings[:3]):
                print("  str", ip, bin(det))
                for row in alpha_link_index[sec.id][ip][:10]:
                    print("    ", row)


        print("Resolve one alpha link")
        src_block = space.blocks[0]
        print("  source block:", src_block)
        print("  source alpha occ:", space.alpha_by_id[src_block.alpha_id].occ)
        print("  source beta  occ:", space.beta_by_id[src_block.beta_id].occ)

        ia = 0
        ib = 0
        row = alpha_link[src_block.alpha_id][ia][0]

        print("  chosen alpha row:", row)

        tgt_block, ia_tgt, ib_tgt, sign, a, i = resolve_alpha_link(space, src_block, ib, row)

        print("  resolved target block:", tgt_block)
        print("  target alpha occ:", space.alpha_by_id[tgt_block.alpha_id].occ if tgt_block else None)
        print("  target beta  occ:", space.beta_by_id[tgt_block.beta_id].occ if tgt_block else None)
        print("  target indices: ia_tgt =", ia_tgt, "ib_tgt =", ib_tgt)
        print("  operator info: a =", a, "i =", i, "sign =", sign)
        print()


        np.random.seed(1)
        h1e = np.random.randn(space.norb, space.norb)
        h1e = 0.5 * (h1e + h1e.T)

        fcivec = np.random.randn(space.ndet)

        ci1 = contract_1e(h1e, fcivec, space, alpha_link, beta_link)

        print("space.ndet =", space.ndet)
        print("fcivec.shape =", fcivec.shape)
        print("ci1.shape =", ci1.shape)
        print("||ci1|| =", np.linalg.norm(ci1))
        print("first few entries:", ci1[:10])


        np.random.seed(1)

        eri = np.random.randn(space.norb, space.norb, space.norb, space.norb)
        fcivec = np.random.randn(space.ndet)

        ci2 = contract_2e(eri, fcivec, space, alpha_link, beta_link)

        print("space.ndet =", space.ndet)
        print("fcivec.shape =", fcivec.shape)
        print("ci2.shape =", ci2.shape)
        print("||ci2|| =", np.linalg.norm(ci2))
        print("first few entries:", ci2[:10])