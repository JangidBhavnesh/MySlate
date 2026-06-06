# Relativistic Hartree–Fock Benchmark Energies

**Basis:** ANO-RCC-VTZP  
**SCF Convergence:** 1×10⁻¹⁴

### Software Versions
| Program | Version |
|----------|----------|
| OpenMolcas | `d8b5cd8618f628876a7e0c692027dc6d` (commit) |
| ORCA | 5.0.4 |
| Psi4 | 1.9.1 |
| PySCF | 2.6.2 |

---

## DKH2 Absolute Energies (Eh)

| Atom | OpenMolcas | ORCA | Psi4 | PySCF |
|------|------------:|------------:|------------:|------------:|
| **Zn** | -1794.2309554841 | -1794.2309578136 | -1794.2309578172 | -1794.2309578171 |
| **Cd** | -5590.2829028569 | -5590.2829212740 | -5590.2829212659 | -5590.2829212659 |
| **Hg** | -19603.8079195666 | -19603.8081169078 | -19603.8081169134 | -19603.8081169123 |

---

## DKH3 Absolute Energies (Eh)

| Atom | Psi4 | PySCF |
|------|------------:|------------:|
| **Zn** | -1794.31745252487 | -1794.31745252483 |
| **Cd** | -5591.51837455907 | -5591.51837455902 |
| **Hg** | -19625.72495753350 | -19625.72495753240 |

---

## DKH4 Absolute Energies (Eh)

| Atom | PySCF |
|------|------------:|
| **Zn** | -1794.30866836286 |
| **Cd** | -5591.33296981271 |
| **Hg** | -19621.75579187100 |

---

## Notes

- All energies are reported in **Hartree (Eh)**.
- The DKH2 benchmarks show agreement between **ORCA**, **Psi4**, and **PySCF** at the sub-µEh level.
- **OpenMolcas** exhibits a small systematic offset relative to the other implementations for DKH2.
- DKH3 and DKH4 benchmarks currently include only the available program implementations.
