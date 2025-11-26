# Downloaded and followed this:
https://nubakery.org/quickstart/installation_guide.html

# To compile on RCC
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

# Configure
../configure CXXFLAGS="-DNDEBUG -O3 -mavx" --enable-mkl --with-boost=$BOOST_ROOT --with-mpi=intel  --prefix=/project/lgagliardi/jangidbhavnesh/Apps/bagelbin
make #(with less threads to avoid memory issues)
make install

