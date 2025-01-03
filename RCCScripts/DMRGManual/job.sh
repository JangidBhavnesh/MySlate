#!/bin/bash

#SBATCH -N 1
#SBATCH --account=pi-lgagliardi
#SBATCH --ntasks=12
#SBATCH --time=02:00:00
#SBATCH --job-name=dmrgtest
#SBATCH --mem=100GB
#SBATCH -p amd
##SBATCH --qos=lgagliardi

# Script to run the manual installed version of the DMRG

# These are the modules used to compile the versions.
# slurm/current   2) rcc/default   3) gcc/10.2.0(default)   4) mkl/2020.up1   5) cmake/3.19(default)   6) openmpi/4.1.0(default)

source ~/.bashrc

module purge
module load slurm
module load rcc
module load gcc/10.2.0
module load mkl/2020.up1
module load openmpi/4.1.0

# Activate the conda env
conda activate block2

# Remove any previosuly added pythonpath
unset PYTHONPATH
unset PYSCF_EXT_PATH

# Set the new path
export PYTHONPATH=/home/jangidbhavnesh/pdir/Apps/dmrgscf:\
/home/jangidbhavnesh/pdir/Apps/block2/build:\
/home/jangidbhavnesh/pdir/Apps/block2:\
/home/jangidbhavnesh/pdir/Apps:\
/home/jangidbhavnesh/pdir/Apps/pyscf:$PYTHONPATH

export PYSCF_EXT_PATH=/home/jangidbhavnesh/pdir/Apps/dmrgscf:\
/home/jangidbhavnesh/pdir/Apps/pyscf:\
/home/jangidbhavnesh/pdir/Apps/pyscf-forge:\
/home/jangidbhavnesh/pdir/Apps:$PYSCF_EXT_PATH


# See the pyscf_config file
cat ~/.pyscf_conf.py

# Now run the job.
/usr/bin/time --verbose python $1  > ${1::-3}.out

