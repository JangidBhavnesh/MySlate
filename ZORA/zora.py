import numpy as np
from scipy.special import erf

from pyscf import lib, dft
from pyscf.dft import numint

# Author: Bhavnesh Jangid

def _gamm_function(t):
    '''
    Gamma function used in the evaluation of the Coulomb potential of a 
    Gaussian charge distribution.
    args:
        t : array_like
            t = alpha * r^2, where alpha is the Gaussian exponent and r is the 
            distance from the center of the Gaussian.
    returns:
        g(t) : array_like
            g(t) = 1 - t/3 + t^2/10 - ... for t < 1e-12
            g(t) = 0.5 * sqrt(pi/t) * erf(sqrt(t)) for t >= 1e-12
    '''
    t = np.asarray(t)
    out = np.empty_like(t)

    small = t < 1e-12
    out[small] = 1.0 - t[small] / 3.0 + t[small]**2 / 10.0

    ts = t[~small]
    out[~small] = 0.5 * np.sqrt(np.pi / ts) * erf(np.sqrt(ts))

    return out


def get_ven(mol, coords):
    r'''
    Compute V(e,N) on grid points.
        V(e,N) = - sum_A Z_A / |r - R_A|
    '''
    ven = np.zeros(coords.shape[0])
    for ia in range(mol.natm):
        z = mol.atom_charge(ia)
        ra = mol.atom_coord(ia)
        r = np.linalg.norm(coords - ra, axis=1)
        ven += -z / np.maximum(r, 1e-14)
    return ven


def get_model_density(mol, coords, model_params):
    r'''
    Compute model density on grid points.
        rho_A(r) = pi^(-3/2) sum_i c_i alpha_i^(3/2)
                   exp[-alpha_i |r - R_A|^2]

    Note: For each atom, sum_i c_i should be close to Z_A.

    '''
    rho = np.zeros(coords.shape[0])

    for ia in range(mol.natm):
        sym = mol.atom_pure_symbol(ia)
        ra = mol.atom_coord(ia)
        assert sym in model_params, f"No model-density parameters for element {sym}"
        r2 = np.einsum("xi,xi->x", coords - ra, coords - ra)
        for ci, alpha in model_params[sym]:
            rho += ci * (alpha / np.pi)**1.5 * np.exp(-alpha * r2)

    return rho


def get_vc_model(mol, coords, model_params):
    r'''
    Compute V(C), the Coulomb potential of the model density.
        V(C)(r) = integral rho_model(t) / |r - t| dt
    '''
    vc = np.zeros(coords.shape[0])

    for ia in range(mol.natm):
        sym = mol.atom_pure_symbol(ia)
        ra = mol.atom_coord(ia)

        assert sym in model_params, f"No model-density parameters for element {sym}"

        r2 = np.einsum("xi,xi->x", coords - ra, coords - ra)

        for ci, alpha in model_params[sym]:
            t = alpha * r2
            # See eq: 10
            vc += (2.0 / np.sqrt(np.pi)* ci * np.sqrt(alpha) * _gamm_function(t))

    return vc


def get_vxa_model(rho, alpha_x=2.0 / 3.0):
    r'''
    Compute V(Xa), the Slater X-alpha exchange potential.
        V_Xalpha = -3/2 * alpha_x * (3/pi)^(1/3) * rho^(1/3)

    Note: alpha_x = 2/3 is Dirac-Slater LDA exchange.
    '''
    rho = np.maximum(rho, 1e-30)
    return ( -1.5 * alpha_x * (3.0 / np.pi)**(1.0 / 3.0) * rho**(1.0 / 3.0) )


def get_vvwn_model(rho):
    r'''
    Compute V(VWN-V), the VWN LDA correlation potential.
    '''
    rho = np.maximum(rho, 1e-30)

    ni = numint.NumInt()

    for xc_name in ["LDA_C_VWN", "LDA_C_VWN_5", "VWN"]:
        try:
            exc, vxc, fxc, kxc = ni.eval_xc(
                xc_name,
                rho,
                spin=0,
                deriv=1,
            )
            return vxc[0]
        except Exception:
            pass

    raise RuntimeError("Could not evaluate VWN correlation potential")


def get_vmodel(mol, coords, model_params, alpha_x=2.0 / 3.0):
    r'''
    Compute the full ZORA model potential on grid points.

        V_model = V(e,N) + V(C) + V(Xa) + V(VWN-V)
    '''
    
    ven = get_ven(mol, coords)
    rho = get_model_density(mol, coords, model_params)
    vc = get_vc_model(mol, coords, model_params)
    vxa = get_vxa_model(rho, alpha_x=alpha_x)
    vvwn = get_vvwn_model(rho)

    return ven + vc + vxa + vvwn


def zora_model_potential(mol, model_params, grids=None, c=lib.param.LIGHT_SPEED, 
                         alpha_x=2.0 / 3.0, max_memory=4000):
    r'''
    Compute scalar-ZORA model-potential correction matrix.

        Delta T_ZORA(mu,nu)
          = integral grad_mu(r) . grad_nu(r)
            * V_model(r) / [4 c^2 - 2 V_model(r)] dr

    This returns only Delta T_ZORA, not the full hcore.
    '''
    if not mol._built:
        mol.build()

    if grids is None:
        grids = dft.gen_grid.Grids(mol)
        grids.level = 8
        grids.prune = None
        grids.build(with_non0tab=True)

    elif grids.coords is None:
        grids.build(with_non0tab=True)

    nao = mol.nao_nr()
    ni = numint.NumInt()

    h_zora = np.zeros((nao, nao))

    for ao, mask, weight, coords in ni.block_loop(
        mol,
        grids,
        nao=nao,
        deriv=1,
        max_memory=max_memory,
    ):
        grad_ao = ao[1:4]

        vmodel = get_vmodel( mol, coords, model_params, alpha_x=alpha_x, )

        factor = vmodel / (4.0 * c**2 - 2.0 * vmodel)

        h_zora += np.einsum("g,xgp,xgq->pq", weight * factor, grad_ao, grad_ao, optimize=True, )

    return 0.5 * (h_zora + h_zora.T)


def get_hcore( mol, model_params, grids=None, c=lib.param.LIGHT_SPEED, 
              alpha_x=2.0 / 3.0, max_memory=2000, ):
    '''
    Get scalar-ZORA(MP) core Hamiltonian.

        hcore = T_NR + V_N + Delta T_ZORA[V_model]

    where

        V_model = V(e,N) + V(C) + V(Xa) + V(VWN-V)
    '''
    if not mol._built:
        mol.build()

    h_kin = mol.intor_symmetric("int1e_kin")
    h_nuc = mol.intor_symmetric("int1e_nuc")

    h_zora_corr = zora_model_potential(
        mol,
        model_params,
        grids=grids,
        c=c,
        alpha_x=alpha_x,
        max_memory=max_memory,
    )

    hcore = h_kin + h_nuc + h_zora_corr

    return hcore


if __name__ == "__main__":
    from pyscf import gto

    mol = gto.M(
        atom="O 0 0 0; H 0 0 1; H 1 0 0",
        basis="ccpvtz",
        unit="Angstrom",
        verbose=4,
    )

    # I need to define model_params for the atoms in the molecule. For example, 
    
    model_params = {
        "H": [(1.0, 1.0)],
        "O": [(8.0, 1.0)],
    }

    hcore = get_hcore(mol, model_params)
    print("hcore shape:", hcore.shape)