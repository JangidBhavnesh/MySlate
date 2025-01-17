#!/bin/bash -l
#SBATCH -N 1
#SBATCH --account=
#SBATCH --tasks-per-node 16
#SBATCH --time=36:00:00
#SBATCH --job-name=..
#SBATCH --mem=120GB
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH -p caslake

# This script has three parts
# 1. Convert the smile string to the xyz (rdkit)
# 2. Optimize the xyz at the semi-empirical level (xtb)
# 3. Optimize the previously optimized geometry at DFT level (Orca)

# Dependancies
# 1. Rdkit (Can be installed with pip or conda)
# 2. XTB (See the xtb.org website)
# 3. Orca ('Straightforward download of binaries'

# Now its show time
# Step-1:
Smile="C(=C=[C+]N)C#CN"
OutputXYZ=Temp1.xyz
python smiletoXYZ.py $Smile $OutputXYZ

# Step-2:
# Read the total charge
charge=$(grep -n '^' $OutputXYZ=Temp1.xyz | sed -n '2p')

# Input parameters for this script:
# Note: Point these variable to the XTB installed path
export XTBHOME=/project/......../xtb-dist
source $XTBHOME/share/xtb/config_env.bash

# Some other required modules

module load mkl/2023.1

export OMP_NUM_THREADS=16
export OMP_STACKSIZE=10G

ulimit -s unlimited

# Show time: 
# See this for more options: https://xtb-docs.readthedocs.io/en/latest/commandline.html
xtb $1 --opt -c $charge --cycles 500 

cp xtbopt.xyz mol1_xtb.xyz
mv xtbopt.xyz mol1_orca.xyz

# Step-3:

module load orca/5.0.4
export PATH=/software/openmpi-4.1.1-el8-x86_64/bin:$PATH
export LD_LIBRARY_PATH=/software/openmpi-4.1.1-el8-x86_64/lib:$LD_LIBRARY_PATH

# Show time
/software/orca-5.0.4-el8-x86_64/bin/orca script1.inp > script1.out



