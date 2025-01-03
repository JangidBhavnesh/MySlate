import numpy as np
import sys
import shutil
import os
from pyscf import gto, mcpdft, scf, tools,lib, mcscf
from pyscf.mcscf import avas,project_init_guess
from pyscf import mcscf, dmrgscf

b = 1.2
mol = gto.Mole(verbose = 4,
    atom = 'N 0 0 0; N 0 0 %f'%b,
    basis = 'cc-pvdz',
    symmetry = True)
mol.build()

mf = scf.RHF(mol)
mf.kernel()

nodes=1
if nodes > 1:
      dmrgscf.settings.MPIPREFIX = f'mpirun -n {nodes} --bind-to bobe'

def getDW(mc):
    dmrgfile = mc.fcisolver.runtimeDir + '/dmrg.out'
    with open(dmrgfile, "r") as f:
        dws = np.array([line.strip().split("|")[-1].split("=")[-1] \
                for line in f if "DW =" in line]).astype(float)
    # Also, copy the dmrg.out to current path
    dmrgout = os.path.join(os.getcwd(), 'dmrg.out')
    shutil.copy(dmrgfile, dmrgout)
    return dws

def get_dmrgsolver(mol, spin=None, Mvalue=500):
    solver = dmrgscf.DMRGCI(mol, maxM=Mvalue)
    solver.memory = int(mol.max_memory/1000)
    solver.nroots = 1
    solver.scratchDirectory = lib.param.TMPDIR
    solver.runtimeDir = lib.param.TMPDIR
    solver.threads = lib.num_threads()
    if spin is not None:
        solver.spin = spin
    return solver

mc = mcscf.CASCI(mf, 8, 8)
mc.fcisolver = get_dmrgsolver(mol)
mc.kernel()

# Get the discarded weights
DWs = getDW(mc)
print(DWs)
