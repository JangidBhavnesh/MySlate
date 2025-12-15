
# Build system: Set of tools and processes that can tract how you want to compile and link the code.
# Example of a build system: Make, Ninja, CMake, MSBuild, etc.

# Three steps
# 1. Make the CMakeLists.txt file
# 2. Run CMake to generate the build system files
# 3. Build the project using the generated build system

cmake_minimum_required(VERSION 3.20.0)
project(LearnCPP VERSION 0.1.0 LANGUAGES C CXX)

add_executable(setup src/00-setup.cpp)
add_executable(main src/01-main.cpp)
add_executable(operator src/02-operator.cpp)
add_executable(basicmath src/03-basicmath.cpp)

set_property(TARGET setup PROPERTY CXX_STANDARD 17)
set_property(TARGET main PROPERTY CXX_STANDARD 17)
set_property(TARGET operator PROPERTY CXX_STANDARD 17)
set_property(TARGET basicmath PROPERTY CXX_STANDARD 17)