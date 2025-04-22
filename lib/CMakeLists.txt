# Adoapted from PySCF, and MRH
# Later on, merge it with PySCF atleast the DKH part

project (bjangid LANGUAGES Fortran C CXX)
set (BJANGID_AUTHORS 		"Bhavnesh Jangid")
set (BJANGID_DESCRIPTION    "Collections of the scripts/code written by Bhavnesh Jangid")
set (BJANGID_EMAIL          "jangidbhavnesh@uchicago.edu")
set (BJANGID_URL            "https://github.com/JangidBhavnesh/MySlate")
set (BJANGID_LICENSE        "GNU General Public License")

cmake_minimum_required(VERSION 3.0)

set (CMAKE_VERBOSE_MAKEFILE OFF)

option (MKL "Compile using the MKL" OFF)
if (MKL)
    set ( ENV{BLA_VENDOR} "Intel10_64lp" )
endif (MKL)

link_directories ($ENV{LD_LIBRARY_PATH})

find_package (LAPACK REQUIRED)

find_package (OpenMP)
if (OPENMP_FOUND)
    set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
endif (OPENMP_FOUND)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -O2")
set(CMAKE_Fortran_FLAGS "${CMAKE_Fortran_FLAGS} -Wall -fbounds-check -fbacktrace -g -O0")


set (DKH_SOURCE_FILES "dkh.f90")
add_library (bjangid_dkh SHARED ${DKH_SOURCE_FILES})
target_link_libraries (bjangid_dkh ${LAPACK_LIBRARIES})
set_target_properties (bjangid_dkh PROPERTIES
    LINKER_LANGUAGE Fortran
    CLEAN_DIRECT_OUTPUT 1
    LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}
    OUTPUT_NAME "dkh")
