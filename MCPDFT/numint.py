import numpy as np
import torch
from torch import Tensor
from pyscf import gto, dft
from skala.pyscf.numint import PySCFNumInt, SkalaOTNumInt
from skala.pyscf.backend import (KS, Array, Grid,
    from_numpy_or_cupy, to_cupy, to_numpy)
from skala.functional.base import ExcFunctionalBase
from skala.pyscf.features import maybe_expand_and_divide, auto_chunk, MGGAFeatureFunction

DEFAULT_FEATURES = ["density", "kin", "grad", "grid_coords", "grid_weights"]
DEFAULT_FEATURES_SET = set(DEFAULT_FEATURES)

'''
Aim: I need to rewrite the numerical integration part for the on-top energy calculation.
'''

class PySCFOTNumInt (PySCFNumInt):
    '''
    Child class of PySCFNumInt to compute the on-top pair density.
    1. Override the gen_rho method to compute the translated_gen_rho.
    2. Write down the method to compute the on-top pair density.
    3. Write down the method to compute the on-top energy.

    SKALA code have explicitly defined the types of various variables.
    I should do the same for better clarity.
    '''
    
    def get_rho(self, mol: gto.Mole, dms: Array, dm2: Array, grids: Grid,
                max_memory: int = 2000) -> Array:
        '''
        Override the gen_rho method to compute the translated_gen_rho.
        '''
        ...
    
    def nr_rks(self, mol: gto.Mole, grids: Grid, xc_code: str | None,
               dms: Array, dm2: Array, max_memory: int = 2000) -> tuple[float, float, Array]:
        '''
        Restricted Kohn-Sham method, applicable if both spin-densities as equal.
        Although, in practice we always use the unrestricted method to compute the 
        on-top energies. But for completeness, I am writing down this method as well.
        '''
        ...

    def nr_uks(self, mol: gto.Mole, grids: Grid, xc_code: str | None,
               dms: Array, dm2: Array, max_memory: int = 2000) -> tuple[float, float, Array]:
        '''
        Unrestricted Kohn-Sham method, spin densities can be different.
        '''
        ...

class SkalaOTNumInt(PySCFOTNumInt):
    SkalaOTNumInt.__doc__ = PySCFOTNumInt.__doc__
    device: torch.device

    def __init__(self, functional: ExcFunctionalBase,
                 chunk_size: int | None = None, device: torch.device | None = 'cpu'):
        self.device = device
        self.func = functional.to(device=self.device)
        self.chunk_size = chunk_size
        
    def from_backend(self, x: Array, device: torch.device | None = 'cpu',
                     transpose: bool = False) -> Tensor:
        return from_numpy_or_cupy(x, device=device or self.device, transpose=transpose)

    def to_backend(self, x: Tensor | list[Tensor]) -> Array | list[Array]:
        if isinstance(x, list):
            return [self.to_backend(y) for y in x]
        if self.device.type == "cuda":
            return to_cupy(x)
        else:
            return to_numpy(x)

    def get_rho(self, mol: gto.Mole, dms: Array, dm2: Array,
                grids: Grid, max_memory: int = 2000, verbose: int = 0) -> Array:
        mol_features = generate_features(mol, self.from_backend(dms), self.from_backend(dm2), 
                                         grids, features={"density"}, chunk_size=self.chunk_size,
                                         max_memory=max_memory, gpu=self.device.type == "cuda")
        return self.to_backend(mol_features["density"].sum(0))

    def __call__(self, mol: gto.Mole, grids: dft.Grids,
                 xc_code: str | None, dms: Tensor, dm2: Tensor,
                 second_order: bool = False, max_memory: int = 2000,
                 )-> tuple[Tensor, Tensor, Tensor]:
        
        dms = dms.requires_grad_()
        mol_features = generate_features(mol, dms, dm2, grids, 
                                         set(self.func.features),chunk_size=self.chunk_size,
                                         max_memory=max_memory, gpu=self.device.type == "cuda")
        
        for k, v in mol_features.items():
            mol_features[k] = v.to(self.device)
        
        E_xc = self.func.get_exc(mol_features)
        
        (V_xc,) = torch.autograd.grad(E_xc, dms, torch.ones_like(E_xc),
                                      retain_graph=second_order, create_graph=second_order)
        rho = mol_features["density"]
        grid_weights = mol_features.get(
            "grid_weights", self.from_backend(grids.weights)
        )
        N = (rho * grid_weights).sum(dim=-1)
        return N, E_xc, V_xc

    def nr_rks(self, mol: gto.Mole, grids: Grid, xc_code: str | None,
               dms: Array, dm2: Array, max_memory: int = 2000) -> tuple[float, float, Array]:
        '''
        Restricted Kohn-Sham method, applicable if both spin-densities as equal.
        Although, in practice we always use the unrestricted method to compute the 
        on-top energies. But for completeness, I am writing down this method as well.
        '''
        dm = dms[0] + dms[1]
        assert len(dms.shape) == 2
        N, E_xc, V_xc = self(
            mol, grids, xc_code, self.from_backend(dm), max_memory=max_memory
        )
        return N.sum().item(), E_xc.item(), self.to_backend(V_xc)

    def nr_uks(self, mol: gto.Mole, grids: Grid, xc_code: str | None,
               dms: Array, dm2: Array, max_memory: int = 2000) -> tuple[float, float, Array]:
        '''
        Unrestricted Kohn-Sham method, spin densities can be different.
        '''
        assert len(dms.shape) == 3 and dms.shape[0] == 2
        N, E_xc, V_xc = self(mol, grids, xc_code, self.from_backend(dms), 
                             self.from_backend(dm2), max_memory=max_memory)
        return self.to_backend(N), E_xc.item(), self.to_backend(V_xc)
    
    class libxc:
        __version__ = None
        __reference__ = None

        @staticmethod
        def is_hybrid_xc(xc: str) -> bool:
            return False

        @staticmethod
        def is_nlc(xc: str) -> bool:
            return False
        
def generate_features(mol: gto.Mole, dms: Tensor,  dm2: Tensor,
                      grids: Grid,features: set[str] | None = None,
                      chunk_size: int | None = None, max_memory: int = 2000,
                      gpu: bool = False,) -> dict[str, Tensor]:
    """
    Generate density features for a given molecule. The density features are stored in a dictionary
    with the keys matching the requested features.
    Parameters
    ----------
    mol: gto.Mole
      the molecule
    dms: Tensor
      1-RDM
    dm2: Tensor
      2-RDM (Especially the cumulant part)
    grids: Grid
      the grid
    features: set[str] | None
      the requested features
    chunk_size: int | None
        a manually specified chunk size for processing the grids, if None the chunk size is determined automatically
    max_memory: int
      the maximum memory to use for calculating the features
    gpu: bool
        whether to use the GPU(4pyscf) for calculations
    Returns
    -------
    dict[str, Tensor]
        A dictionary containing the requested features. The keys are the feature names,
        and the values are the corresponding tensors.
    """
    features = features or DEFAULT_FEATURES_SET

    with_spin = True if len(dms.shape) == 3 else False # Redudant.

    if gpu and dms.device.type != "cuda":
        raise ValueError("Density matrix must be on the GPU when gpu=True.")

    mol_features = {}

    if "grid_coords" in features:
        mol_features["grid_coords"] = from_numpy_or_cupy(
            grids.coords, device=dms.device, dtype=dms.dtype
        )

    if "grid_weights" in features:
        mol_features["grid_weights"] = from_numpy_or_cupy(
            grids.weights, device=dms.device, dtype=dms.dtype
        )

    if "coarse_0_atomic_coords" in features:
        mol_features["coarse_0_atomic_coords"] = from_numpy_or_cupy(
            mol.atom_coords(), device=dms.device, dtype=dms.dtype)

    with_mgga_feature = ("density" in features
                         or "grad" in features
                         or "kin" in features
                         or "lapl" in features)
    if with_mgga_feature:
        mgga_features = auto_chunk(dms, dm2, mol, grids,
                                   MGGAFeatureFunction(with_density="density" in features,
                                                       with_grad="grad" in features,
                                                       with_kin="kin" in features,
                                                       with_lapl="lapl" in features),
                                                       block_size=chunk_size,
                                                       max_memory=max_memory,
                                                       fix_block_size=chunk_size is None,
                                                       gpu=gpu)
        for feature in mgga_features:
            mol_features[feature] = maybe_expand_and_divide(
                mgga_features[feature], not with_spin, 2)

    return mol_features


if __name__ == "__main__":
    from pyscf import gto, dft
    mol = gto.M(
        atom="""Ne 0 0 0""",
        basis='6-31G',
        spin=0,
        charge=0,
        max_memory=40000,
        verbose = 4
    )
    # ks = SkalaKS(mol, xc="skala")
    # ks.with_dftd3 = None
    # ks.kernel()

    from skala.functional import load_functional
    from skala.pyscf.numint import SkalaNumInt

    func = load_functional("skala")
    newdf = dft.UKS(mol,).sfx2c1e()
    newdf.max_cycle = 500
    newdf.init_guess = 'atom'
    newdf.xc = 'custom'
    newdf.with_dftd3 = None
    newdf.grids.level = 6
    newdf.conv_tol = 1e-9
    newdf._numint = SkalaNumInt(load_functional("skala"))
    newdf.kernel()

