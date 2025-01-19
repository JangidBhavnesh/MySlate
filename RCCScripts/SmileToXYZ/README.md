# Overview

This script is used to generate the structure from smile strings and optimizes it at DFT level.

1. Convert the smile string to the xyz (rdkit)
2. Optimize the xyz at the semi-empirical level (xtb)
3. Optimize the previously optimized geometry at DFT level (Orca)
