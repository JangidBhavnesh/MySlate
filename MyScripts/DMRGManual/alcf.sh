# Submission script for the polaris.
# In this script, I have used own compiled PySCF, block2 and mrh.
#!/bin/bash -l
#PBS -N AFFINITY
#PBS -l select=1
#PBS -l walltime=24:00:00
#PBS -l filesystems=home:eagle
#PBS -q preemptable
#PBS -A  LASSCF_gpudev

# Go to workdir
cd /grand/LASSCF_gpudev/jangidbhavnesh/software/Testing/forJeff/

# Modules
module use /soft/modulefiles
. /grand/LASSCF_gpudev/jangidbhavnesh/software/block2/bin/activate # Activating venv
module swap PrgEnv-nvhpc PrgEnv-gnu
module load cudatoolkit-standalone
module load spack-pe-gnu/0.6.1 cmake
module unload darshan
module load gcc-native/12.3
module load oneapi/release/2025.0.1

export MKLROOT=/soft/compilers/oneapi/release/2025.0/mkl/2025.0/lib
export LD_LIBRARY_PATH=/soft/compilers/oneapi/release/2025.0/compiler/2025.0/lib:\
/soft/compilers/oneapi/release/2025.0/mkl/2025.0/lib/intel64:$LD_LIBRARY_PATH

export PYTHONPATH=/grand/LASSCF_gpudev/jangidbhavnesh/software/forblock:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/forblock/mrh/gpu:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/forblock/pyscf:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/dmrgscf:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/block2-preview/build:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/block2-preview:\
/soft/xalt/3.0.2-202408282050/site_packages:$PYTHONPATH

export PYSCF_EXT_PATH=/grand/LASSCF_gpudev/jangidbhavnesh/software/forblock:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/forblock/pyscf-forge:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/forblock/mrh/gpu:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/forblock/pyscf:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/dmrgscf:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/block2-preview/build:\
/grand/LASSCF_gpudev/jangidbhavnesh/software/block2-preview:\
/soft/xalt/3.0.2-202408282050/site_packages:$PYSCF_EXT_PATH

# Now run
python Dimer2.py Dimer2.xyz > Dimer2.out
