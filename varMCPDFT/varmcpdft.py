import numpy as np
import scipy.linalg
from functools import reduce
from pyscf import gto, scf, lib
from pyscf.soscf import ciah

logger = lib.logger
# Author: Bhavnesh Jangid <jangidbhavnesh@uchicago.edu> 

# Variational Multi-Configurational Pair-Density Functional Theory

# Step-1: Define the gradient, hessian operator and hessian diagonal operator for the CIAH optimizer
# Step-2: Define the energy functional
# Step-3: Define the main VMC-PDFT class

def _basis_transform(op, mo1, mo2=None):
    if mo2 is None: mo2 = mo1
    return reduce(np.dot, (mo2.conj().T, op, mo1))

def gen_g_h_op(mcpdft, mo, u, casdm1, casdm2, eris):
    '''
    Generate gradient, hessian operator and hessian diagonal for CIAH optimizer
    '''
    ncore = mcpdft.ncore
    ncas = mcpdft.ncas
    nelecas = mcpdft.nelecas
    nmo = mo.shape[1]
    nocc = ncore + ncas
    nvir = nmo - nocc
    
    dm1 = np.zeros((nmo, nmo), dtype=casdm1.dtype)
    idx = np.arange(ncore)
    dm1[idx, idx] = 2.0
    dm1[ncore:nocc,ncore:nocc] = casdm1

    # Needed to be improved:

    jkcaa = np.empty((nocc,ncas))
    # part2, part3
    vhf_a = np.empty((nmo,nmo))
    # part1 ~ (J + 2K)
    dm2tmp = casdm2.transpose(1,2,0,3) + casdm2.transpose(0,2,1,3)
    dm2tmp = dm2tmp.reshape(ncas**2,-1)
    hdm2 = np.empty((nmo,ncas,nmo,ncas))
    g_dm2 = np.empty((nmo,ncas))
    for i in range(nmo):
        jbuf = eris.ppaa[i]
        kbuf = eris.papa[i]
        if i < nocc:
            jkcaa[i] = np.einsum('ik,ik->i', 6*kbuf[:,i]-2*jbuf[i], casdm1)
        vhf_a[i] =(np.einsum('quv,uv->q', jbuf, casdm1) -
                   np.einsum('uqv,uv->q', kbuf, casdm1) * .5)
        jtmp = lib.dot(jbuf.reshape(nmo,-1), casdm2.reshape(ncas*ncas,-1))
        jtmp = jtmp.reshape(nmo,ncas,ncas)
        ktmp = lib.dot(kbuf.transpose(1,0,2).reshape(nmo,-1), dm2tmp)
        hdm2[i] = (ktmp.reshape(nmo,ncas,ncas)+jtmp).transpose(1,0,2)
        g_dm2[i] = np.einsum('uuv->v', jtmp[ncore:nocc])
    
    vhf_ca = eris.vhf_c + vhf_a
    # Improvement completed

    # Compute gradient
    hcore = mcpdft.get_hcore()
    h1e_mo = _basis_transform(hcore, mo)
    g = np.zeros((nmo, nmo), dtype=mo.dtype)
    g[:, :ncore] = 2.0 * (h1e_mo[:,:ncore] + vhf_ca[:,:ncore])
    g[:, ncore:nocc] = np.dot(h1e_mo[:,ncore:nocc]+eris.vhf_c[:,ncore:nocc], casdm1)
    g[:,ncore:nocc] += g_dm2

    def gorb_update(u, fcivec):
        uc = u[:,:ncore].copy()
        ua = u[:,ncore:nocc].copy()
        rmat = u - np.eye(nmo)
        ra = rmat[:,ncore:nocc].copy()

        mo1 = np.dot(mo, u)
        mo_c = np.dot(mo, uc)
        mo_a = np.dot(mo, ua)
        dm_c = 2.0 * np.dot(mo_c, mo_c.conj().T) 

        casdm1, casdm2 = mcpdft.fcisolver.make_rdm12(fcivec, ncas, nelecas)
        dm_a = _basis_transform(casdm1, mo_a.conj().T)
        vj, vk = mcpdft.get_jk(mcpdft.mol, (dm_c, dm_a))
        vhf_c = _basis_transform(vj[0]-vk[0]*.5, mo1[:,:nocc], mo1)
        vhf_a = _basis_transform(vj[1]-vk[1]*.5, mo1[:,:nocc], mo1)
        h1e_mo1 = _basis_transform(h1e_mo, u[:,:nocc], u)

        p1aa = np.empty((nmo,ncas,ncas*ncas))
        paa1 = np.empty((nmo,ncas*ncas,ncas))
        aaaa = np.empty([ncas]*4)
        for i in range(nmo):
            jbuf = eris.ppaa[i]
            kbuf = eris.papa[i]
            p1aa[i] = lib.dot(ua.T, jbuf.reshape(nmo,-1))
            paa1[i] = lib.dot(kbuf.transpose(0,2,1).reshape(-1,nmo), ra)
            if ncore <= i < nocc:
                aaaa[i-ncore] = jbuf[ncore:nocc]

        g = np.zeros((nmo, nmo), dtype=mo.dtype)
        g[:,:ncore] = 2.0 * (h1e_mo1[:,:ncore] + vhf_c[:,:ncore] + vhf_a[:,:ncore])
        g[:,ncore:nocc] = np.dot(h1e_mo1[:,ncore:nocc]+vhf_c[:,ncore:nocc], casdm1)
        
        p1aa = lib.dot(u.conj().T, p1aa.reshape(nmo,-1)).reshape(nmo,ncas,ncas,ncas)
        paa1 = lib.dot(u.conj().T, paa1.reshape(nmo,-1)).reshape(nmo,ncas,ncas,ncas)
        p1aa += paa1
        p1aa += paa1.transpose(0,1,3,2)
        
        g[:,ncore:nocc] += np.einsum('puwx,wxuv->pv', p1aa, casdm2)
        return mcpdft.pack_uniq_var(g-g.T)
    
    # Diagonal of Hessian
    h_diag = np.einsum('ii,jj->ij', h1e_mo, dm1)
    h_diag -= h1e_mo * dm1
    h_diag = h_diag + h_diag.conj().T

    g_diag = g.diagonal().real
    h_diag -= g_diag + g_diag.reshape(-1,1)
    idx = np.arange(nmo)
    h_diag[idx, idx] += 2.0 * g_diag

    v_diag = vhf_ca.diagonal().real
    h_diag[:, :ncore] += 2.0 * v_diag.reshape(-1,1)
    h_diag[:ncore] += 2.0 * v_diag
    idx = np.arange(ncore)
    h_diag[idx, idx] -= 4.0 * v_diag[:idx]

    tmp = np.einsum('ii,jj->ij', eris.vhf_c, casdm1)
    h_diag[:, ncore:nocc] += tmp
    h_diag[ncore:nocc, :] += tmp.conj().T

    tmp = -1.0 * eris.vhf_c[ncore:nocc, ncore:nocc] * casdm1
    h_diag[ncore:nocc, ncore:nocc] += tmp + tmp.conj().T

    h_diag[:nocc, ncore:nocc] -= jkcaa
    h_diag[ncore:nocc, :nocc] -= jkcaa.conj().T
    v_diag = np.einsum('ijij->ij', hdm2)
    h_diag[ncore:nocc, :] += v_diag.conj().T
    h_diag[:, ncore:nocc] += v_diag

    g_orb = mcpdft.pack_uniq_var(g - g.T)
    h_diag = mcpdft.pack_uniq_var(h_diag)

    def h_op(x):
        x2 = None
        return mcpdft.pack_uniq_var(x2)
    
    return g_orb, gorb_update, h_op, h_diag

def rotate_orb_cc(mcpdft, mo, fcivec, fcasdm1, fcasdm2, eris,
                  x0_guess=None, conv_tol_grad=1e-4, max_stepsize=None, verbose=None):
    
    log = logger.new_logger(mcpdft, verbose)
    if max_stepsize is None:
        max_stepsize = mcpdft.max_stepsize
    
    t3m = (logger.process_clock(), logger.perf_counter())
    u = 1
    g_orb, gorb_update, h_op, h_diag \
        = gen_g_h_op(mcpdft, mo, u, fcasdm1(), fcasdm2(), eris)
    
    g_kf = g_orb
    norm_gkf = norm_gorb = np.linalg.norm(g_orb)
    log.debug('  |g|=%5.3g', norm_gorb)
    t3m = log.timer('gen_h_op', *t3m)

    if norm_gorb < 0.3*conv_tol_grad:
        u = mcpdft.update_rotate_matrix(g_orb*0)
        # Generators: Learn more about this.
        yield u, g_orb, 1, x0_guess
        return

    def precond(x,e):
        hdiagd = h_diag - (e - mcpdft.ah_level_shift)
        hdiagd[abs(hdiagd) < 1e-8] = 1e-8
        x /= hdiagd
        norm_x = np.linalg.norm(x)
        x *= 1/norm_x
        return x

    jkcount = 0
    if x0_guess is None: x0_guess = g_orb

    imic = 0
    dr = 0
    ikf = 0
    g_op = lambda: g_orb
    problem_size = g_orb.size

    for ah_end, ihop, w, dxi, hdxi, residual, seig \
        in ciah.davidson_cc(h_op, g_op, precond, x0_guess,
                            tol=mcpdft.ah_conv_tol,max_cycle=mcpdft.ah_max_cycle,
                            lindep=mcpdft.ah_lindep, verbose=log):
        norm_residual = np.linalg.norm(residual)
        if (ah_end or ihop == mcpdft.ah_max_cycle or
            ((norm_residual < mcpdft.ah_start_tol) and (ihop >= mcpdft.ah_start_cycle)) or(seig < mcpdft.ah_lindep)):
            imic +=1
            dxmax = np.max(abs(dxi))
            if ihop == problem_size:
                log.debug1('...Hx=g fully converged for small systems')
            elif dxmax > max_stepsize:
                scale = max_stepsize/dxmax
                log.debug1('...scale rotation size %g', scale)
                dxi *= scale
                hdxi *= scale
            
            g_orb = g_orb + hdxi
            dr = dr + dxi
            norm_gorb = np.linalg.norm(g_orb)
            norm_dxi = np.linalg.norm(dxi)
            norm_dr = np.linalg.norm(dr)

            log.debug(' imic %2d(%2d) |g[o]|=%5.3g '
                      'max(|x|)=%5.3g |dr|=%5.3g eig=%5.3g seig=%5.3g',
                      imic, ihop, norm_gorb, norm_dxi, dxmax, norm_dr, w, seig)
            
            ikf +=1
            if ikf > 1 and norm_gorb > norm_gkf*mcpdft.ah_grad_trust_region:
                g_orb = g_orb - hdxi
                dr -= dxi
                log.debug('|g| >> keyframe, Restore to previous step')
                break

            elif (norm_gorb < 0.3*conv_tol_grad):
                break

            elif (ikf >= max(mcpdft.kf_interval, -np.log(norm_dr + 1e-7)) or 
                  norm_gorb < norm_gkf/mcpdft.kf_trust_region):
                ikf = 0
                u = mcpdft.update_rotate_matrix(dr, u)
                t3m = log.timer('aug_hess in %2d inner iters' % (imic), *t3m)
                yield u, g_kf, ihop*jkcount, dxi

                t3m = (logger.process_clock(), logger.perf_counter())

                g_kf1 = gorb_update(u, fcivec())
                jkcount +=1
                norm_gkf1 = np.linalg.norm(g_kf1)
                norm_dg = np.linalg.norm(g_kf1 - g_orb)
                log.debug(' |g|=%5.3g (keyframe), |g - correction|=%5.3g',
                          norm_gkf1, norm_dg)
                
                if (norm_dg > norm_gorb * mcpdft.ah_grad_trust_region and
                    norm_gkf1 > norm_gkf and 
                    norm_gkf1 > norm_gkf * mcpdft.ah_grad_trust_region):
                    log.debug( ' Keyframe |g|=%5.3g | g_last|=%5.3g out of trust region',norm_gkf1, norm_gkf)
                    dr = -1. * dxi * (1 - mcpdft.scale_restoration)
                    g_kf = g_kf1
                    break

                t3m = log.timer('gen h_op', *t3m)
                g_orb = g_kf1 = g_kf1
                norm_gorb = norm_gkf = norm_gkf1
                dr[:] = 0.0

    u = mcpdft.update_rotate_matrix(dr, u)
    yield u, g_orb, ihop + jkcount, dxi