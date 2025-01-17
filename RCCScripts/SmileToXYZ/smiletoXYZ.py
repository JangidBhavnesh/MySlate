import sys
from rdkit import Chem
from rdkit.Chem import AllChem

def calculate_total_charge(molecule):
    # Calculate the total charge
    total_charge = sum(atom.GetFormalCharge() for atom in molecule.GetAtoms())
    return total_charge

def smiles_to_xyz(smiles):
    # Convert SMILES to RDKit molecule
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("SMILES string could not be converted to a molecule.")

    # Generate 3D coordinates
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, AllChem.ETKDG())
    AllChem.MMFFOptimizeMolecule(mol)

    # Prepare the XYZ output
    num_atoms = mol.GetNumAtoms()
    atoms = [mol.GetAtomWithIdx(i) for i in range(num_atoms)]
    coords = mol.GetConformer().GetPositions()
    totalcharge = calculate_total_charge(mol)
    xyz_content = f"{num_atoms}\n"
    xyz_content += totalcharge # This is total charge
    for atom, coord in zip(atoms, coords):
        xyz_content += f"{atom.GetSymbol()} {coord[0]:.4f} {coord[1]:.4f} {coord[2]:.4f}\n"
    return xyz_content

def sanityCheck():
    if len(sys.argv) != 3:
        raise NotImplementedError(
            "This script requires exactly two arguments: 'SMILES_string' and the output filename.\n"
            "Usage: python smiles_to_xyz.py 'SMILES_string' 'output_filename'")
    
if __name__ == "__main__":
    # Sanity Check
    sanityCheck()
    # Smile String
    smilesstring = sys.argv[1]
    try:
        # Write the output xyz file
        xyz_output = smiles_to_xyz(smilesstring)
        with open(sys.argv[2], "w") as f:
            print(xyz_output, file=f)
    except ValueError as e:
        print(str(e))

