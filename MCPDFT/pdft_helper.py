from pyscf import lib
import numpy as np
from pyscf.dft.numint import _dot_ao_dm


def _grid_ao2mo (mol, ao, mo_coeff, non0tab=None, shls_slice=None,
        ao_loc=None):
    nderiv, ngrid, _ = ao.shape
    nmo = mo_coeff.shape[-1]
    mo = np.empty ((nderiv,nmo,ngrid), dtype=mo_coeff.dtype, order='C')
    mo = mo.transpose (0,2,1)
    if shls_slice is None: shls_slice = (0, mol.nbas)
    if ao_loc is None: ao_loc = mol.ao_loc_nr ()
    for ideriv in range (nderiv):
        ao_i = ao[ideriv,:,:]
        mo[ideriv] = _dot_ao_dm (mol, ao_i, mo_coeff, non0tab, shls_slice,
            ao_loc, out=mo[ideriv])
    return mo

def get_ontop_pair_density (mc, rho, ao, cascm2, mo_cas, deriv=0,
        non0tab=None):
    '''
    Compute the on-top pair density Pi(r) from the one-body densities rho(r)
    and the two-body cumulant cascm2 in the active space.

    I am hardcoding this for deriv=0 only.
    '''
    logger = lib.logger
    mol = mc._scf.mol
    if deriv > 0:
        raise NotImplementedError ("Derivatives of on-top pair density "
            "not implemented yet.")
    
    # Fix dimensionality of rho and ao
    rho_reshape = False
    ao_reshape = False
    
    if rho.ndim == 2:
        rho_reshape = True
        rho = rho.reshape(rho.shape[0], 1, rho.shape[1])
    
    if ao.ndim == 2:
        ao_reshape = True
        ao = ao.reshape(1, ao.shape[0], ao.shape[1])

    # First cumulant and derivatives (chain rule! product rule!)
    t0 = (logger.process_clock (), logger.perf_counter ())
    Pi_shape = (1, rho.shape[-1])
    Pi = np.zeros(Pi_shape, dtype=rho.dtype)
    Pi[0] = rho[0,0] * rho[1,0]
    
    t0 = logger.timer_debug1 (mc, 'otpd first cumulant', *t0)

    grid2amo = _grid_ao2mo (mol, ao, mo_cas, non0tab=non0tab)
    t0 = logger.timer (mc, 'otpd ao2mo', *t0)
    gridkern = np.zeros (grid2amo.shape + (grid2amo.shape[2],),
        dtype=grid2amo.dtype)
    gridkern[0] = grid2amo[0,:,:,None] * grid2amo[0,:,None,:]
    wrk0 = np.tensordot (gridkern[0], cascm2, axes=2)
    Pi[0] += (gridkern[0] * wrk0).sum ((1,2)) / 2

    t0 = logger.timer_debug1 (mc, 'otpd second cumulant 0th derivative', *t0)
    
    if rho_reshape:
        Pi = Pi.reshape (Pi.shape[1])
        rho = rho.reshape (rho.shape[0], rho.shape[2])
    if ao_reshape:
        ao = ao.reshape (ao.shape[1], ao.shape[2])

    return Pi