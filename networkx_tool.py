# %%
import numpy as np
import os
import subprocess
from rdkit import Chem

import base64
from io import BytesIO
from html import escape
from itertools import islice
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D
from IPython.display import HTML, display

atomic_number = {'H': 1, 'Li': 3, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Br': 35, 'I': 53}
r0 = {
    (1, 1): 0.74,  # H–H
    (1, 3): 1.60,  # H–Li
    (1, 6): 1.10,  # H–C
    (1, 8): 0.96,  # H–O
    (3, 3): 2.67,  # Li–Li
    (3, 6): 2.10,  # Li–C, approximate
    (3, 8): 2.00,  # Li–O coordination, approximate
    (6, 6): 1.54,  # C–C single bond
    (6, 8): 1.43,  # C–O single bond
    (8, 8): 1.48,  # O–O single bond
}

class Molecule():
    def __init__(self,natoms,atoms,atnums,coords):
        self.natoms = natoms
        self.atoms = atoms
        self.atnums = atnums
        self.coords = coords

def calc_distance(coord1,coord2):
    return np.linalg.norm(coord2-coord1)



def read_trajectory_file(traj_file="trajectory.xyz"):
    nlines = 0
    natoms = 0
    nframes = 0
    mol_list = []
    exclude_atom = [10]
    with open(traj_file) as f:
        natoms = int(f.readline())
        nlines = int(sum(1 for _ in f)+1)
        print(int(nlines)/(int(natoms)+2))
        nframes = int(int(nlines)/(int(natoms)+2))
        
        f.seek(0)
        for i in range(nframes):
            atoms = np.empty(0,dtype=object)
            atnums = np.empty(0,dtype=np.int32)
            coords = np.empty((0,3),dtype=np.float32)
            natoms = int(f.readline())
            title = f.readline()

            for a in range(natoms):
                if a in exclude_atom:
                    fill = f.readline()
                    continue
                atom, x,y,z = f.readline().split()
                coords = np.append(coords,np.array([[float(x),float(y),float(z)]]),axis=0)
                atoms = np.append(atoms, atom)
                atnums = np.append(atnums, atomic_number[atom])
            mol_list.append(Molecule(natoms-len(exclude_atom),atoms,atnums,coords))
    return mol_list

def calc_adjmatrix(mol, offset):
    natoms = mol.natoms
    atnums = mol.atnums
    coords = mol.coords
    adjmatrix = np.zeros((natoms,natoms),dtype=np.float32)
    for i in range(natoms):
        for j in range(natoms):
            if i == j:
                continue
            pair = (tuple(sorted((mol.atnums[i],mol.atnums[j]))))
            if calc_distance(coords[i],coords[j]) < r0[pair] + offset:
                adjmatrix[i,j] = 1
            # adjmatrix[i,j] =  
    # with np.printoptions(precision=4, suppress=True, linewidth=200):
    #     print(adjmatrix)
    return adjmatrix

def adjacency_to_single_bond_smiles(adjacency, atomic_numbers, formal_charges=None):
    """Convert a symmetric adjacency matrix that includes all H atoms."""
    mol = Chem.RWMol()
    for i, atomic_number in enumerate(atomic_numbers):
        atom = Chem.Atom(int(atomic_number))
        atom.SetNoImplicit(True)
        if formal_charges is not None:
            atom.SetFormalCharge(int(formal_charges[i]))
        mol.AddAtom(atom)

    rows, cols = np.nonzero(np.triu(adjacency, k=1))
    for i, j in zip(rows, cols):
        mol.AddBond(int(i), int(j), Chem.BondType.SINGLE)

    mol = mol.GetMol()
    Chem.SanitizeMol(mol)
    return Chem.MolToSmiles(Chem.RemoveHs(mol))

def draw_structure(smiles):
    params = Chem.SmilesParserParams()
    params.removeHs = False

    drawing_smiles = smiles.replace(r"\(", "(")
    mol = Chem.MolFromSmiles(drawing_smiles, params)

    if mol is None:
        return f"Cannot parse: <code>{escape(smiles)}</code>"

    mol = Chem.AddHs(mol)

    draw_options = rdMolDraw2D.MolDrawOptions()
    draw_options.includeRadicals = False

    image = Draw.MolToImage(mol, size=(350, 200), options=draw_options)

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    return f'<img src="data:image/png;base64,{encoded}" alt="Structure">'

def extract_frame(frame_index, trajectory_file):
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")

    trajectory = Path(trajectory_file)
    current_index = 0

    with trajectory.open("r", encoding="utf-8") as source:
        for header in source:
            if not header.strip():
                continue

            natoms = int(header)
            frame = list(islice(source, natoms + 1))  # Comment line and atoms
            if len(frame) != natoms + 1:
                raise ValueError(f"Incomplete XYZ frame {current_index}")

            if current_index == frame_index:
                output = trajectory.with_name(
                    f"{trajectory.stem}_frame_{frame_index}.xyz"
                )
                with output.open("w", encoding="utf-8") as xyz:
                    xyz.write(header)
                    xyz.writelines(frame)
                return

            current_index += 1

    raise IndexError(f"Frame {frame_index} is out of range")


if __name__ == "__main__":
    ############## settings ##############
    offset = 0.1        
    nsameframes =5    # number of same adjmatrix of consecutive frames to classify a molecule 
    ######################################
    mol_list = read_trajectory_file()
    adjmatrix_list = []
    natoms = mol_list[0].natoms
    adjmatrix_last = np.empty((natoms,natoms),dtype=np.float32)
    adjmatrix_test = np.empty((natoms,natoms),dtype=np.float32)
    index_products = []
    #for i in range(len(mol_list)):
    for i in range(len(mol_list)):
        adjmatrix = calc_adjmatrix(mol_list[i], offset = 0.1)
        if i == 0:
            adjmatrix_last = calc_adjmatrix(mol_list[i], offset = 0.1)
            adjmatrix_list.append(calc_adjmatrix(mol_list[i], offset = 0.1))
            # print(adjmatrix_last)
            continue

        if count > 0:
            if np.array_equal(adjmatrix_test,adjmatrix):
                if count >= nsameframes:
                    adjmatrix_list.append(calc_adjmatrix(mol_list[i], offset = 0.1))
                    adjmatrix_last = adjmatrix
                    count = 0
                    index_products.append(i)
                    print(i)
                else:
                    count += 1
            else:
                count = 0
            continue
        if np.array_equal(adjmatrix,adjmatrix_last):
            # adjmatrix_list.append(calc_adjmatrix(mol_list[i], offset = 0.1))
            continue
        if not np.array_equal(adjmatrix,adjmatrix_last):
            adjmatrix_test = adjmatrix
            count = 1
    for adj in adjmatrix_list:
        print(adjacency_to_single_bond_smiles(adj,mol_list[0].atnums))
        display(HTML(draw_structure(adjacency_to_single_bond_smiles(adj,mol_list[0].atnums))))
        
    # extract_frame(index_products[0], trajectory_file="trajectory.xyz")





# %%
