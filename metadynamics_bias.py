import numpy as np
kB = 1.380649e-23          # J/K
u = 1.66053906892e-27   # kg per atomic mass unit
BOHR_TO_ANGSTROM = 0.529177210903
hartree_J = 4.359744722206e-18
atomic_number = {'H': 1, 'Li': 3, 'B': 5, 'C': 6, 'N': 7, 'O': 8, 'F': 9, 'Si': 14, 'P': 15, 'S': 16, 'Cl': 17, 'Br': 35, 'I': 53}
#atomic_weight = {'H': 1.008, 'Li': 6.941, 'B': 10.811, 'C': 12.011,
atomic_weight = {'H': 4.000, 'Li': 6.941, 'B': 10.811, 'C': 12.011,
                 'N': 14.006, 'O': 15.999, 'F': 18.998, 'Ne': 20.180,
                 'Na': 22.990, 'Mg': 24.305, 'Al': 26.982, 'Si':  28.086,
                 'P': 30.974, 'S': 32.065, 'Cl': 35.453, 'Ar': 39.948,
                 'K': 39.098, 'Ca': 40.078, 'Ti': 47.867, 'Fe': 55.845,
                 'Zn': 65.38, 'Se': 78.971, 'Br': 79.904, 'Kr': 83.798,
                 'Mo': 95.96, 'Ru': 101.07, 'Sn': 118.710, 'Te': 127.60,
                 'I': 126.904, 'Xe': 131.293}

#r_0 = {(1,1): 0.9, (1,6): 1.3, (1,8): 1.2, (1,3): 1.9, (3,6): 2.5, (3,8): 2.4, (3,3): 3.2, (6,7): 1.7, (6,6) : 1.8, (7,7): 1.6}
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
def calc_distance(atom1, atom2):
    distance = np.linalg.norm(atom1-atom2)
    return distance

def calc_center_of_mass(atoms,coords):
    x = np.zeros(3,dtype=np.float32)
    mass = 0.0
    for i in range(len(coords)):
        m = atomic_weight[atoms[i]]
        x += m*coords[i]
        mass += m
    return x/mass

def calc_center_of_interaction(coords):
    x = np.zeros(3,dtype=np.float32)
    norm = 0.0
    for i in range(len(coords)):
        x += coords[i]
        norm += 1.0
    return x/norm

def calc_metadynamics_rmsd(natoms,numbers,masses,coords,refcoords,refcount,kpush,alpha,exclude_atom):#,refcoords_perm,kpush_perm,alpha_perm):
    if len(exclude_atom) > 0:
        exclude_atom.sort(reverse=True)
        natoms -= len(exclude_atom)
        for ex in exclude_atom:
            masses = np.delete(masses,ex)
            coords = np.delete(coords,ex,axis=0)
            refcoords = np.delete(refcoords,ex,axis=1)
            #refcoords_perm = np.delete(refcoords_perm,ex,axis=1)

    fbym = np.zeros((natoms,3),dtype=np.float32)
    acc = np.zeros((natoms, 3),dtype=np.float32)

    # Remove translational degrees of freedom for current coordinates
    x = coords[:] - calc_center_of_interaction(coords[:])

    for i in range(len(refcoords)):
        # Scaling factor
        fac = 2.0 / ( 1.0 + np.exp(-0.03*refcount[i]) ) - 1.0

        # Remove translational degrees of freedom for reference coordinates
        y = refcoords[i][:] - calc_center_of_interaction(refcoords[i][:])
        #val2 = rmsd.rmsd(x,y,numbers,numbers,True,True,1e-9)

        # Correlation matrix
        R = np.zeros((3,3),dtype=np.float32)
        for j in range(natoms):
            R += np.outer(x[j],y[j])

        # Quaternion matrix
        F = np.zeros((4,4),dtype=np.float32)
        # Diagonal elements
        F[0,0] = R[0,0] + R[1,1] + R[2,2]
        F[1,1] = R[0,0] - R[1,1] - R[2,2]
        F[2,2] = -R[0,0] + R[1,1] - R[2,2]
        F[3,3] = -R[0,0] - R[1,1] + R[2,2]
        # Off-diagonal elements
        F[0,1] = F[1,0] = R[1,2] - R[2,1]
        F[0,2] = F[2,0] = R[2,0] - R[0,2]
        F[0,3] = F[3,0] = R[0,1] - R[1,0]
        F[1,2] = F[2,1] = R[0,1] + R[1,0]
        F[1,3] = F[3,1] = R[0,2] + R[2,0]
        F[2,3] = F[3,2] = R[1,2] + R[2,1]
        # Determine largest eigenvalue and corresponding eigenvector for rotation matrix
        eigenvalues,eigenvectors = np.linalg.eig(F)
        lmax = np.max(eigenvalues)
        imax = np.argmax(eigenvalues)
        RMSD = np.sqrt( ( np.sum(x*x) + np.sum(y*y) - 2.0*lmax )/ natoms )
        q = eigenvectors[:,imax]

        # Calculate rotation matrix
        U = np.zeros((3,3),dtype=np.float32)
        # Diagonal elements
        U[0,0] = q[0]**2 + q[1]**2 - q[2]**2 - q[3]**2
        U[1,1] = q[0]**2 - q[1]**2 + q[2]**2 - q[3]**2
        U[2,2] = q[0]**2 - q[1]**2 - q[2]**2 + q[3]**2
        # Off-diagonal elements
        U[0,1] = 2.0*( q[1]*q[2] - q[0]*q[3] )
        U[1,0] = 2.0*( q[1]*q[2] + q[0]*q[3] )
        U[0,2] = 2.0*( q[1]*q[3] + q[0]*q[2] )
        U[2,0] = 2.0*( q[1]*q[3] - q[0]*q[2] )
        U[1,2] = 2.0*( q[2]*q[3] - q[0]*q[1] )
        U[2,1] = 2.0*( q[2]*q[3] + q[0]*q[1] )
        # for j in range(natoms):
        #     fbym[j] += fac * ( x[j] - (U.T).dot(y[j]) ) / masses[j]  # Normalization is added below and RMSD value cancels

        delta = x - y @ U

        rmsd2_bohr = np.sum(delta * delta) / (
            natoms * BOHR_TO_ANGSTROM**2
        )

        gaussian = np.exp(-alpha * rmsd2_bohr)
        fbym += fac * gaussian * delta / masses[:, None]
    acc = (0.496147525704 * 2.0 * alpha * kpush / (natoms * BOHR_TO_ANGSTROM)) * fbym   #   0.496147525704 = Conversion from Eh/(bohr * amu) to A/fs**2
    fbym = np.zeros((natoms,3),dtype=np.float32)
    # for i in range(len(refcoords_perm)):
    #     # No Scaling factor for permanent refcoords
    #     #fac = 2.0 / ( 1.0 + np.exp(-0.03*refcount[i]) ) - 1.0

    #     # Remove translational degrees of freedom for reference coordinates
    #     y = refcoords_perm[i][:] - calc_center_of_interaction(refcoords_perm[i][:])
    #     #val2 = rmsd.rmsd(x,y,numbers,numbers,True,True,1e-9)

    #     # Correlation matrix
    #     R = np.zeros((3,3),dtype=np.float32)
    #     for j in range(natoms):
    #         R += np.outer(x[j],y[j])

    #     # Quaternion matrix
    #     F = np.zeros((4,4),dtype=np.float32)
    #     # Diagonal elements
    #     F[0,0] = R[0,0] + R[1,1] + R[2,2]
    #     F[1,1] = R[0,0] - R[1,1] - R[2,2]
    #     F[2,2] = -R[0,0] + R[1,1] - R[2,2]
    #     F[3,3] = -R[0,0] - R[1,1] + R[2,2]
    #     # Off-diagonal elements
    #     F[0,1] = F[1,0] = R[1,2] - R[2,1]
    #     F[0,2] = F[2,0] = R[2,0] - R[0,2]
    #     F[0,3] = F[3,0] = R[0,1] - R[1,0]
    #     F[1,2] = F[2,1] = R[0,1] + R[1,0]
    #     F[1,3] = F[3,1] = R[0,2] + R[2,0]
    #     F[2,3] = F[3,2] = R[1,2] + R[2,1]
    #     # Determine largest eigenvalue and corresponding eigenvector for rotation matrix
    #     eigenvalues,eigenvectors = np.linalg.eig(F)
    #     lmax = np.max(eigenvalues)
    #     imax = np.argmax(eigenvalues)
    #     RMSD = np.sqrt( ( np.sum(x*x) + np.sum(y*y) - 2.0*lmax )/ natoms )
    #     q = eigenvectors[:,imax]

    #     # Calculate rotation matrix
    #     U = np.zeros((3,3),dtype=np.float32)
    #     # Diagonal elements
    #     U[0,0] = q[0]**2 + q[1]**2 - q[2]**2 - q[3]**2
    #     U[1,1] = q[0]**2 - q[1]**2 + q[2]**2 - q[3]**2
    #     U[2,2] = q[0]**2 - q[1]**2 - q[2]**2 + q[3]**2
    #     # Off-diagonal elements
    #     U[0,1] = 2.0*( q[1]*q[2] - q[0]*q[3] )
    #     U[1,0] = 2.0*( q[1]*q[2] + q[0]*q[3] )
    #     U[0,2] = 2.0*( q[1]*q[3] + q[0]*q[2] )
    #     U[2,0] = 2.0*( q[1]*q[3] - q[0]*q[2] )
    #     U[1,2] = 2.0*( q[2]*q[3] - q[0]*q[1] )
    #     U[2,1] = 2.0*( q[2]*q[3] + q[0]*q[1] )
    #     # for j in range(natoms):
    #     #     fbym[j] += fac * ( x[j] - (U.T).dot(y[j]) ) / masses[j]  # Normalization is added below and RMSD value cancels

    #     delta_perm = x - y @ U

    #     rmsd2_bohr = np.sum(delta_perm * delta_perm) / (
    #         natoms * BOHR_TO_ANGSTROM**2
    #     )

    #     gaussian = np.exp(-alpha_perm * rmsd2_bohr)
    #     fbym += gaussian * delta_perm / masses[:, None]
    # acc += (0.496147525704 * 2.0 * alpha_perm * kpush_perm / (natoms * BOHR_TO_ANGSTROM)) * fbym
  
    if len(exclude_atom) > 0:
        exclude_atom.sort()
        for ex in exclude_atom:
            acc = np.insert(acc, ex,np.array([[float(0),float(0),float(0)]]),axis=0)
    return acc, np.linalg.norm(delta)


def calc_pairs(natoms, coords, exclude_atom):
    
    pairs = []
    if len(exclude_atom) > 0:
        exclude_atom.sort(reverse=True)
        for ex in exclude_atom:
            coords = np.delete(coords,ex,axis=0)
    x = coords
    for j in range(natoms-len(exclude_atom)):
        for k in range(j):
            if j == k: continue
            distance = calc_distance(x[j],x[k])
            if distance <= 1.65:     #determine bond neighbours
                pairs.append((j,k))
    print(pairs)
    return pairs

def calc_metadynamics_bonds(natoms,numbers,masses,coords,refcoords,refcount,kpush,alpha,pairs_list):#,refcoords_perm,kpush_perm,alpha_perm,pairs_list_perm):
    x = coords / BOHR_TO_ANGSTROM   #convert to Bohr
    # print(x)
    # print(coords)

    acc = np.zeros((natoms, 3),dtype=np.float32)
    force = np.zeros((natoms, 3),dtype=np.float32)
    delta = 0.0
    delta_perm = 0.0
    for i in range(len(refcoords)):
        fac = 2.0 / ( 1.0 + np.exp(-0.03*refcount[i]) ) - 1.0
        delta = 0.0
        y = refcoords[i][:] / BOHR_TO_ANGSTROM  #convert to Bohr
        pairs = pairs_list[i]
        delta_dev = {}
        for j,k in pairs:
            r_pair = x[j]-x[k]
            r_pair_ref = y[j]-y[k]
            delta += (np.linalg.norm(r_pair) - np.linalg.norm(r_pair_ref)) / np.sqrt(len(pairs))
            delta_dev[(j,k)] = (r_pair / np.linalg.norm(r_pair)) / np.sqrt(len(pairs)) 

        # Force derivation
        pre_factor = 2*alpha*fac*kpush*delta*np.exp(-alpha * delta * delta)
        for j,k in pairs:
            force[j] += pre_factor * delta_dev[(j,k)]
            force[k] -= pre_factor * delta_dev[(j,k)]

    # for i in range(len(refcoords_perm)):
    #     delta_perm = 0.0
    #     y = refcoords_perm[i][:] / BOHR_TO_ANGSTROM  #convert to Bohr
    #     pairs = pairs_list_perm[i]
    #     delta_dev = {}
    #     for j,k in pairs:
    #         r_pair = x[j]-x[k]
    #         r_pair_ref = y[j]-y[k]
    #         delta_perm += (np.linalg.norm(r_pair) - np.linalg.norm(r_pair_ref)) / np.sqrt(len(pairs))
    #         delta_dev[(j,k)] = (r_pair / np.linalg.norm(r_pair)) / np.sqrt(len(pairs)) 
    #     # print(delta_dev)

    #     # Force derivation
    #     pre_factor = 2*alpha_perm*kpush_perm*delta_perm*np.exp(-alpha_perm * delta_perm * delta_perm)
    #     for j,k in pairs:
    #         force[j] += pre_factor * delta_dev[(j,k)]
    #         force[k] -= pre_factor * delta_dev[(j,k)]

    return (0.496147525704 * force)/ (masses[:,None]), delta, delta_perm

def calc_metadynamics_bondsnorm(natoms,numbers,masses,coords,refcoords,refcount,kpush,alpha,pairs_list):
    x = coords / BOHR_TO_ANGSTROM   #convert to Bohr
    acc = np.zeros((natoms, 3),dtype=np.float32)
    force = np.zeros((natoms, 3),dtype=np.float32)
    
    for i in range(len(refcoords)):
        fac = 2.0 / ( 1.0 + np.exp(-0.03*refcount[i]) ) - 1.0
        delta = 0.0
        y = refcoords[i][:] / BOHR_TO_ANGSTROM  #convert to Bohr
        pairs = pairs_list[i]
        delta_dev = {}
        for j,k in pairs:
            r_pair = x[j]-x[k]
            r_pair_ref = y[j]-y[k]
            delta += (1/(len(pairs)))*(np.linalg.norm(r_pair) - np.linalg.norm(r_pair_ref))**2 #/ natoms
            delta_dev[(j,k)] = (2/len(pairs)) * (np.linalg.norm(r_pair) - np.linalg.norm(r_pair_ref)) * (r_pair / np.linalg.norm(r_pair))
        delta  = np.sqrt(delta)
        # Force derivation
        pre_factor = 2*alpha*fac*kpush*np.exp(-alpha * delta * delta)
        for j,k in pairs:
            force[j] += pre_factor * delta_dev[(j,k)]
            force[k] -= pre_factor * delta_dev[(j,k)]
        # print(force)
    # print(force/ masses[:,None])
    return (0.496147525704 * force)/ (masses[:,None])#*natoms)




def calc_sprint(natoms,numbers,masses,coords,exclude_atom=[]):
    if len(exclude_atom) > 0:
        exclude_atom.sort(reverse=True)
        natoms -= len(exclude_atom)
        for ex in exclude_atom:
            masses = np.delete(masses,ex)
            coords = np.delete(coords,ex,axis=0)
            numbers = np.delete(numbers,ex)
    n = 6
    m = 12
    x = coords # no need for conversion in Bohr due to r_ij/r_0
    acc = np.zeros((natoms, 3),dtype=np.float32)
    force = np.zeros((natoms, 3),dtype=np.float32)
    a = np.zeros((natoms, natoms),dtype=np.float32)     # adjacency matrix a_ij

    for i in range(natoms):
        for j in range(natoms):
            if i == j: continue
            a[i][j] = (
                        (1-(np.linalg.norm(x[i]-x[j])/r0[tuple(sorted((numbers[i],numbers[j])))])**n) 
                         /
                        (1-(np.linalg.norm(x[i]-x[j])/r0[tuple(sorted((numbers[i],numbers[j])))])**m)
                      )

    eigenvalue, eigenvector = np.linalg.eigh(a)
    lambda_max = eigenvalue[-1]
    v_max = np.abs(eigenvector[:,-1])
    sprint = np.sqrt(natoms) * lambda_max * v_max
    return sprint, eigenvalue, eigenvector


def calc_metadynamics_sprint(natoms,numbers,masses,coords,refcoords,refcount,kpush,alpha,exclude_atom,sprint_list):#,sprint_list_perm):
    if len(exclude_atom) > 0:
            exclude_atom.sort(reverse=True)
            natoms -= len(exclude_atom)
            for ex in exclude_atom:
                masses = np.delete(masses,ex)
                coords = np.delete(coords,ex,axis=0)
                numbers = np.delete(numbers,ex)
    n = 6
    m = 12
    x = coords / BOHR_TO_ANGSTROM   #convert to Bohr
    delta_sqrt = 0
    acc = np.zeros((natoms, 3),dtype=np.float32)
    force = np.zeros((natoms, 3),dtype=np.float32)
    # a_dev = np.zeros((natoms, natoms),dtype=np.float32)
    # Calculate Sprint Derivatives : dS_i / da_JK 
    a_dev = np.zeros((natoms,natoms,3),dtype=np.float32)
    sprint_dev = np.zeros((natoms,natoms,natoms),dtype=np.float32)   # first index sprint_i second and third for a_jk
    
    lambda_dev = 0
    v_dev = 0
    
    sprint, eigenvalue, eigenvector = calc_sprint(natoms,numbers,masses,coords)
    lambda_max = eigenvalue[-1]
    lambda_other = eigenvalue[:-1]
    v_max = np.abs(eigenvector[:,-1])
    v_other = eigenvector[:,:-1]
    for j in range(natoms):
        for k in range(j):
            delta_pos = x[j] - x[k]
            distance = np.linalg.norm(delta_pos)

            r0_jk = r0[tuple(sorted((numbers[j],numbers[k])))] / BOHR_TO_ANGSTROM
            q = distance / r0_jk
            a_dev[j,k] =(
                            (
                                m * q**(m - 1) * (1.0 - q**n)
                                - n * q**(n - 1) * (1.0 - q**m)
                            ) / (r0_jk * (1.0 - q**m)**2) 
                        ) * (delta_pos/distance)
            lambda_dev = 2* v_max[j] * v_max[k]
            v_dev= v_other @  (
                                        (v_other[j,:] * v_max[k] + v_other[k,:] * v_max[j])
                                        / (lambda_max - lambda_other)
                                    )
            
            sprint_dev[:,j,k] = np.sqrt(natoms) *   (
                                                        v_max * lambda_dev + lambda_max * v_dev
                                                    )
    
    order = np.arange(natoms)
    for i in range(len(sprint_list)):
        fac = 2.0 / ( 1.0 + np.exp(-0.03*refcount[i]) ) - 1.0
        sprint_ref = sprint_list[i][:]
        sprint_sorted = sprint.copy()
        sprint_ref_sorted = sprint.copy()
        for Z in np.unique(numbers):
            mask = numbers == Z
            sprint_sorted[mask] = np.sort(sprint[mask])
            sprint_ref_sorted[mask] = np.sort(sprint_ref[mask])
            idx = np.flatnonzero(numbers == Z)
            order[idx] = idx[np.argsort(sprint[idx])]
        delta = sprint_sorted - sprint_ref_sorted
        delta_sqrt = np.dot(delta,delta)
    
        dgauß_dsprint_sorted =  -2.0 * fac * kpush * alpha * delta * np.exp(-alpha * delta_sqrt)    ## dG/dS_i  sorted declining
        dgauß_dsprint = np.empty_like(dgauß_dsprint_sorted) 
        dgauß_dsprint[order] = dgauß_dsprint_sorted                                            ## dG/dS_I original order
        for j in range(natoms):
            for k in range(j):
                pair_force = -(dgauß_dsprint @ sprint_dev[:, j, k]) * a_dev[j, k]               ## sum_i (dG/dS_i * dS_i / da_jk) * da_jk/dr_j
                force[j] += pair_force
                force[k] -= pair_force


    # for i in range(len(sprint_list_perm)):
    #         # fac = 2.0 / ( 1.0 + np.exp(-0.03*refcount[i]) ) - 1.0
    #         sprint_ref = sprint_list_perm[i][:]
    #         sprint_sorted = sprint.copy()
    #         sprint_ref_sorted = sprint.copy()
    #         for Z in np.unique(numbers):
    #             mask = numbers == Z
    #             sprint_sorted[mask] = np.sort(sprint[mask])
    #             sprint_ref_sorted[mask] = np.sort(sprint_ref[mask])
    #             idx = np.flatnonzero(numbers == Z)
    #             order[idx] = idx[np.argsort(sprint[idx])]
    #         delta = sprint_sorted - sprint_ref_sorted
    #         delta_sqrt_perm = np.dot(delta,delta)
        
    #         dgauß_dsprint_sorted =  -2.0 * fac * kpush * alpha * delta * np.exp(-alpha * delta_sqrt_perm)    ## dG/dS_i  sorted declining
    #         dgauß_dsprint = np.empty_like(dgauß_dsprint_sorted) 
    #         dgauß_dsprint[order] = dgauß_dsprint_sorted                                            ## dG/dS_I original order
    #         for j in range(natoms):
    #             for k in range(j):
    #                 pair_force = -(dgauß_dsprint @ sprint_dev[:, j, k]) * a_dev[j, k]               ## sum_i (dG/dS_i * dS_i / da_jk) * da_jk/dr_j
    #                 force[j] += pair_force
    #                 force[k] -= pair_force
            
    acc = 0.496147525704 * force / masses[:,None]
    if len(exclude_atom) > 0:
            exclude_atom.sort()
            for ex in exclude_atom:
                acc = np.insert(acc, ex,np.array([[float(0),float(0),float(0)]]),axis=0)
    force_magnitudes = np.linalg.norm(force, axis=1)
    i_max = np.argmax(force_magnitudes)
    return acc, delta_sqrt, force_magnitudes[i_max]