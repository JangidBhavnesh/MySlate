import numpy as np
import matplotlib.pyplot as plt

'''
In this code, basically I have tried to calulate the population of final double hole state.
That is important for the Auger Spectral intensity calculation.
'''
# AO basis: TODO: read it from the .h5 of the OpenMolcas
basis_lines = [
    'C1  1s   ',
    'C1  2s   ',
    'C1  *s   ',
    'C1  *s   ',
    'C1  2px  ',
    'C1  *px  ',
    'C1  *px  ',
    'C1  2py  ',
    'C1  *py  ',
    'C1  *py  ',
    'C1  2pz  ',
    'C1  *pz  ',
    'C1  *pz  ',
    'C1  *d2- ',
    'C1  *d2- ',
    'C1  *d1- ',
    'C1  *d1- ',
    'C1  *d0  ',
    'C1  *d0  ',
    'C1  *d1+ ',
    'C1  *d1+ ',
    'C1  *d2+ ',
    'C1  *d2+ ',
    'C1  *f3- ',
    'C1  *f2- ',
    'C1  *f1- ',
    'C1  *f0  ',
    'C1  *f1+ ',
    'C1  *f2+ ',
    'C1  *f3+ ',
    'F2  1s   ',
    'F2  2s   ',
    'F2  *s   ',
    'F2  *s   ',
    'F2  2px  ',
    'F2  *px  ',
    'F2  *px  ',
    'F2  2py  ',
    'F2  *py  ',
    'F2  *py  ',
    'F2  2pz  ',
    'F2  *pz  ',
    'F2  *pz  ',
    'F2  *d2- ',
    'F2  *d2- ',
    'F2  *d1- ',
    'F2  *d1- ',
    'F2  *d0  ',
    'F2  *d0  ',
    'F2  *d1+ ',
    'F2  *d1+ ',
    'F2  *d2+ ',
    'F2  *d2+ ',
    'F2  *f3- ',
    'F2  *f2- ',
    'F2  *f1- ',
    'F2  *f0  ',
    'F2  *f1+ ',
    'F2  *f2+ ',
    'F2  *f3+ ',
    'F3  1s   ',
    'F3  2s   ',
    'F3  *s   ',
    'F3  *s   ',
    'F3  2px  ',
    'F3  *px  ',
    'F3  *px  ',
    'F3  2py  ',
    'F3  *py  ',
    'F3  *py  ',
    'F3  2pz  ',
    'F3  *pz  ',
    'F3  *pz  ',
    'F3  *d2- ',
    'F3  *d2- ',
    'F3  *d1- ',
    'F3  *d1- ',
    'F3  *d0  ',
    'F3  *d0  ',
    'F3  *d1+ ',
    'F3  *d1+ ',
    'F3  *d2+ ',
    'F3  *d2+ ',
    'F3  *f3- ',
    'F3  *f2- ',
    'F3  *f1- ',
    'F3  *f0  ',
    'F3  *f1+ ',
    'F3  *f2+ ',
    'F3  *f3+ ',
    'F4  1s   ',
    'F4  2s   ',
    'F4  *s   ',
    'F4  *s   ',
    'F4  2px  ',
    'F4  *px  ',
    'F4  *px  ',
    'F4  2py  ',
    'F4  *py  ',
    'F4  *py  ',
    'F4  2pz  ',
    'F4  *pz  ',
    'F4  *pz  ',
    'F4  *d2- ',
    'F4  *d2- ',
    'F4  *d1- ',
    'F4  *d1- ',
    'F4  *d0  ',
    'F4  *d0  ',
    'F4  *d1+ ',
    'F4  *d1+ ',
    'F4  *d2+ ',
    'F4  *d2+ ',
    'F4  *f3- ',
    'F4  *f2- ',
    'F4  *f1- ',
    'F4  *f0  ',
    'F4  *f1+ ',
    'F4  *f2+ ',
    'F4  *f3+ ',
    'F5  1s   ',
    'F5  2s   ',
    'F5  *s   ',
    'F5  *s   ',
    'F5  2px  ',
    'F5  *px  ',
    'F5  *px  ',
    'F5  2py  ',
    'F5  *py  ',
    'F5  *py  ',
    'F5  2pz  ',
    'F5  *pz  ',
    'F5  *pz  ',
    'F5  *d2- ',
    'F5  *d2- ',
    'F5  *d1- ',
    'F5  *d1- ',
    'F5  *d0  ',
    'F5  *d0  ',
    'F5  *d1+ ',
    'F5  *d1+ ',
    'F5  *d2+ ',
    'F5  *d2+ ',
    'F5  *f3- ',
    'F5  *f2- ',
    'F5  *f1- ',
    'F5  *f0  ',
    'F5  *f1+ ',
    'F5  *f2+ ',
    'F5  *f3+ ',
]


def read_cmo_file(filename):
    '''
    Read CMO file and extract relevant data.
    args:
        filename: Name of TDMs file for the Auger
    return 
        data: dict
    '''
    data = {}
    with open(filename) as f:
        lines = [line.strip() for line in f]
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if line.startswith("# Basis func"):
            data['basis'] = int(lines[i+1]); i += 2
        elif line.startswith("# Active orb"):
            data['ncas'] = int(lines[i+1]); i += 2
        elif line.startswith("# CMO1 Molecular orbitals"):
            arr = []
            i += 1
            while len(arr) < data['ncas']:
                if lines[i].startswith("# Symm"):
                    coeffs = []
                    i += 1
                    while len(coeffs) < data['basis']:
                        coeffs += [float(x) for x in lines[i].split()]
                        i += 1
                    arr.append(coeffs)
                else:
                    i += 1
            data['MO1'] = np.array(arr).T
        elif line.startswith("# CMO2 Molecular orbitals"):
            arr = []
            i += 1
            while len(arr) < data['ncas']:
                if lines[i].startswith("# Symm"):
                    coeffs = []
                    i += 1
                    while len(coeffs) < data['basis']:
                        coeffs += [float(x) for x in lines[i].split()]
                        i += 1
                    arr.append(coeffs)
                else:
                    i += 1
            data['MO2'] = np.array(arr).T
        elif line.startswith("# 1-e Dyson orbital"):
            i += 1
            while not lines[i].startswith("# Symmetry Block elements"): i += 1
            target_len = int(lines[i].split(":")[1]); i += 1
            dyson = []
            while len(dyson) < target_len:
                if lines[i] and not lines[i].startswith("#"):
                    parts = lines[i].split()
                    if len(parts) == 2:
                        dyson.append(float(parts[1]))
                i += 1
            data['dyson1'] = np.array(dyson).reshape(-1, 1)
        elif line.startswith("# 2-e reduced TDM"):
            i += 1
            while not lines[i].startswith("# Symmetry Block elements"): i += 1
            target_len = int(lines[i].split(":")[1]); i += 1
            dyson = []
            while len(dyson) < target_len:
                if lines[i] and not lines[i].startswith("#"):
                    dyson += [float(x) for x in lines[i].split()]
                i += 1
            data['dyson2'] = np.array(dyson).reshape(-1, 1)
        else:
            i += 1
    return data

# Based on the given molecule, run this.
intensity={}
for iroot in range(2, 231):
    data = read_cmo_file(f"r2TM_SDA_{iroot:03d}_001")
    dysonorb = data['dyson1']
    CMO1 = data['MO1']
    CMO2 = data['MO2']
    dysoninao = CMO1 @ dysonorb
    dysoninao /= np.linalg.norm(dysoninao)
    cpop = np.dot(dysoninao[:30].flatten().T, dysoninao[:30].flatten())
    intensity[iroot] = cpop * 100

# Plot the final distribution.
nroots = list(intensity.keys())
values = list(intensity.values()) #* 100
plt.scatter(list(range(1, len(nroots)+1)), values)
plt.xlabel('State Number')
plt.ylabel('Population (in %)')
plt.tight_layout()
plt.savefig('cpop_distribution.png', dpi=200)
