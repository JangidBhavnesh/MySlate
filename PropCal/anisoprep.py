import numpy as np

# Author: Bhavnesh Jangid <jangidbhavnesh@uchicago.edu>


class ANISOFileWriter:
    '''
    This class provides methods to write various sections of the ANISO file
    including source, format, number of atoms, atom labels, coordinates,
    and various properties related to the calculation.
    '''
    def __init__(self, filename, data):
        '''
        args:
            filename (str): The name of the file to write.
            data (dict): A dictionary containing the data to write.
                          The keys should match the expected ANISO file format.
        '''
        self.filename = filename
        self.data = data

    def write_general(self, ky, val):
        '''
        args:
            ky (str): The key for the data to write.
            val (any): The value associated with the key.
        returns:
            str: Formatted string in ASCII format.
        '''

        if isinstance(val, int):
            return f"${ky}\n{val}\n\n"

        elif isinstance(val, str):
            return f"${ky}\n{val}\n\n"

        elif isinstance(val, list):
            
            if all(isinstance(i, (int, float)) for i in val):
                return f"${ky}\n{' '.join(map(str, val))}\n\n"

            elif all(isinstance(i, list) for i in val):
                val_str = '\n'.join(' '.join(map(str, sublist)) for sublist in val)
                return f"${ky}\n{val_str}\n\n"

            elif all(isinstance(i, str) for i in val):
                return f"${ky}\n{' '.join(val)}\n\n"

            else:
                raise ValueError(f"Unsupported list format for key: {ky}")

        elif isinstance(val, np.ndarray):
            shape = list(val.shape)
            _data = val.flatten()
            lines = [''.join(f"{val:22.14E}" for val in _data[i:i+5]) for i in range(0, len(_data), 5)]
            return f"${ky}\n{' '.join(map(str, shape))}\n" + '\n'.join(lines) + '\n\n'

        else:
            raise ValueError(f"Unsupported data type for key: {ky}")

    def save_to_file(self):
        with open(self.filename, 'w', encoding='ascii') as f:
            for ky, val in self.data.items():
                f.write(self.write_general(ky, val))

if __name__ == "__main__":
    # Example usage of the ANISOFileWriter class
    
    nss = 40
    nstate = 10

    data = {
        'source': 'MOLCAS  /user/bhavnesh/ProductionRun/build\nVERSION v25.02-122-g2eccb097a',
        'format': '2021',
        'natoms': 16,
        'atomlbl': ['CO1', 'O2', 'O3', 'O5', 'O6', 'O7', 'O8', 'O13', 'N4', 'H9', 'H10', 'H11', 'H12', 'H14', 'H15', 'H16'],
        'coords': [
            [-2.80118, 9.91634, 19.40386],
            [-3.5966, 12.00284, 20.51731],
            [-5.12835, 10.85934, 19.53431],
            [-5.70975, 12.39302, 20.99406],
            [-1.30202341, 11.67611386, 19.17300658],
            [-3.84191, 9.45315, 21.48634],
            [-1.27500262, 8.12582233, 19.1863431],
            [-3.9461199, 9.65426823, 17.4847636],
            [-4.8502, 11.78071, 20.36823],
            [-1.2363631, 12.09677337, 18.41017549],
            [-1.07910455, 7.59540828, 19.85227241],
            [-3.30514987, 9.28034259, 22.26327382],
            [-4.79957696, 9.43862752, 21.55163236],
            [-4.64801074, 9.00163025, 17.42987361],
            [-3.73273676, 10.19508893, 16.72083912],
            [-0.75470916, 11.94100908, 19.91589125],
        ],
        'nss': 40,
        'nstate': 10,
        'nmult': 1,
        'imult': [4],
        'nroot': [10],
        'szproj': [-2, -1, 1, 2] * 10,
        'multiplicity': [4] * 10,
        'eso': np.array([0.0] * nss, dtype=np.float64),
        'esfs': np.array([0.0] * nstate, dtype=np.float64),
        'angmom_x': np.array([0.0] * (nstate * nstate), dtype=np.float64).reshape(nstate, nstate),
        'angmom_y': np.array([0.0] * (nstate * nstate), dtype=np.float64).reshape(nstate, nstate),
        'angmom_z': np.array([0.0] * (nstate * nstate), dtype=np.float64).reshape(nstate, nstate),
        'amfi_x': np.array([0.0] * (nstate * nstate), dtype=np.float64).reshape(nstate, nstate),
        'amfi_y': np.array([0.0] * (nstate * nstate), dtype=np.float64).reshape(nstate, nstate),
        'amfi_z': np.array([0.0] * (nstate * nstate), dtype=np.float64).reshape(nstate, nstate),
        'edmom_x': np.array([0.0] * (nstate * nstate), dtype=np.float64).reshape(nstate, nstate),
        'edmom_y': np.array([0.0] * (nstate * nstate), dtype=np.float64).reshape(nstate, nstate),
        'edmom_z': np.array([0.0] * (nstate * nstate), dtype=np.float64).reshape(nstate, nstate),
        'magn_xr': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'magn_xi': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'magn_yr': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'magn_yi': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'magn_zr': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'magn_zi': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'spin_xr': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'spin_xi': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'spin_yr': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'spin_yi': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'spin_zr': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'spin_zi': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'edipm_xr': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'edipm_xi': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'edipm_yr': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'edipm_yi': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'edipm_zr': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'edipm_zi': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'eigenr': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'eigeni': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'hsor': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
        'hsoi': np.array([0.0] * (nss * nss), dtype=np.float64).reshape(nss, nss),
    }

    fil = ANISOFileWriter('MolcasRun.ansio', data = data)
    fil.save_to_file()