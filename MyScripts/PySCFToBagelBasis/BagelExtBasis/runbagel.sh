#!/bin/bash -l
#SBATCH -N 1
#SBATCH --account=pi-lgagliardi
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH -t 48:00:00
#SBATCH --job-name=dekapna
#SBATCH --mem=1000G
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH -p qnext
#SBATCH --qos=qnext

module purge
module load slurm
module load rcc
module load mkl/2023.1
module load intel/2022.0
module load intelmpi/2021.5+intel-2022.0
module load boost/1.75.0

# Activate conda for python uses
CONDA_BASE=$(conda info --base)
source $CONDA_BASE/etc/profile.d/conda.sh
conda activate /project/lgagliardi/jangidbhavnesh/Apps/anaconda3

# Path settings
export BAGEL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export BAGEL=/project/lgagliardi/jangidbhavnesh/Apps/bagelbin/bin/BAGEL

# Now run 
mpirun $BAGEL $1 > ${1::-5}.out
