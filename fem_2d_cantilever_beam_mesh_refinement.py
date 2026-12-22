# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# FEM analysis of a cantilever beam under a uniform distributed load   #
# 2D plane stress formulation using Q1 quadrilateral elements         #
# Mesh refinement and comparison with analytical beam theory           #
# See Fish and Belytschko (2007), Problem 9.10, Fig. 9.20               #
# -------------------------------------------------------------------- #
import numpy as np
import matplotlib.pyplot as plt

def gauss(num_gauss_points):
    if num_gauss_points == 1:
        gp = np.array([0.0])
        w = np.array([2.0])
    elif num_gauss_points == 2:
        gp = np.array([-0.5773502692, 0.5773502692])
        w = np.array([1.0, 1.0])
    elif num_gauss_points == 3:
        gp = np.array([-0.7745966692, 0.0, 0.7745966692])
        w = np.array([0.5555555556, 0.8888888889, 0.5555555556])
    else:
        raise ValueError("Quadrature rule not implemented for num_gauss_points > 3")
    return w, gp

def generate_Q1_2d_mesh_rect(Lx, Ly, nx, ny):
    x_spacing = np.linspace(0, Lx, nx + 1)
    y_spacing = np.linspace(0, Ly, ny + 1)
    xx, yy = np.meshgrid(x_spacing, y_spacing, indexing='ij')
    Nnode = xx.size
    node_position = np.column_stack((xx.ravel(), yy.ravel()))
    Nel = nx * ny
    elemental_node_idx = np.zeros((Nel, 4), dtype=int)
    kk = 0
    for i in range(nx):
        for j in range(ny):
            # Lower left, lower right, upper right, upper left
            n1 = i     * (ny + 1) + j
            n2 = (i+1) * (ny + 1) + j
            n3 = (i+1) * (ny + 1) + (j+1)
            n4 = i     * (ny + 1) + (j+1)
            elemental_node_idx[kk, :] = [n1, n2, n3, n4]
            kk += 1
    tol = 1e-10
    boundary_node_idx = {
        'W': np.where(np.isclose(node_position[:, 0], 0, atol=tol))[0],
        'E': np.where(np.isclose(node_position[:, 0], Lx, atol=tol))[0],
        'S': np.where(np.isclose(node_position[:, 1], 0, atol=tol))[0],
        'N': np.where(np.isclose(node_position[:, 1], Ly, atol=tol))[0]
    }
    boundary_element_idx = {k: [] for k in ['W', 'E', 'S', 'N']}
    for i in range(Nel):
        elem_nodes = elemental_node_idx[i, :]
        for b in ['W', 'E', 'S', 'N']:
            if np.any(np.isin(elem_nodes, boundary_node_idx[b])):
                boundary_element_idx[b].append(i)
    for k in boundary_element_idx:
        boundary_element_idx[k] = np.unique(boundary_element_idx[k])
    dofs_per_cell = 4
    return dofs_per_cell, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx, Nel

def Q1_2d_shapefun_value(psi, eta):
    N = np.zeros(4)
    N[0] = 0.25 * (1 - psi) * (1 - eta)
    N[1] = 0.25 * (1 + psi) * (1 - eta)
    N[2] = 0.25 * (1 + psi) * (1 + eta)
    N[3] = 0.25 * (1 - psi) * (1 + eta)
    return N

def Q1_2d_shapefun_sym_grad(psi, eta, C):
    GN = 0.25 * np.array([
        [eta - 1, 1 - eta, 1 + eta, -eta - 1],
        [psi - 1, -psi - 1, 1 + psi, 1 - psi]
    ])
    J = GN @ C
    detJ = np.linalg.det(J)
    BB = np.linalg.solve(J, GN)
    B = np.zeros((3, 8))
    for i in range(4):
        B[0, 2*i]     = BB[0, i]
        B[1, 2*i+1]   = BB[1, i]
        B[2, 2*i]     = BB[1, i]
        B[2, 2*i+1]   = BB[0, i]
    return B, detJ

def solve_system(K, f, essential_bc, flags):
    K_mod = K.copy()
    f_mod = f.copy()
    n = len(f_mod)
    for i in range(n):
        if flags[i] == 1:
            f_mod -= K_mod[:, i] * essential_bc[i]
            K_mod[i, :] = 0
            K_mod[:, i] = 0
            K_mod[i, i] = 1
            f_mod[i] = essential_bc[i]
    d = np.linalg.solve(K_mod, f_mod)
    return d

# ---------- Problem Setup ----------
E = 3e11           # Young's modulus [Pa]
nu = 0.3           # Poisson's ratio
Lx = 4.0           # Beam length [m]
Ly = 0.4          # Beam height [m]
dofs_per_node = 2  # 2 DOFs/node

# Mesh choices (choose one)
mesh_cases = [(2,5), (4,10), (8,20)]
case_id = 2  # 0, 1, or 2 for 2x5, 4x10, 8x20
ny, nx = mesh_cases[case_id]

Ngp = 2              # Gauss points
q_load = -1000.0      # Distributed load on top edge [N/m]

# [1] Mesh Generation
dofs_per_cell, node_position, elemental_node_idx, boundary_node_idx, boundary_element_idx, Nel = generate_Q1_2d_mesh_rect(Lx, Ly, nx, ny)
Nnode = node_position.shape[0]
w, gp = gauss(Ngp)

# [2] Dirichlet BC (fixed left edge)
Dbc       = np.zeros(Nnode * dofs_per_node)
Dbc_flags = np.zeros(Nnode * dofs_per_node)
idx = boundary_node_idx['W']
Dbc[2*idx]   = 0
Dbc[2*idx+1] = 0
Dbc_flags[2*idx]   = 1
Dbc_flags[2*idx+1] = 1

# [3] Elasticity tensor (Voigt)
D = E / (1 - nu**2) * np.array([
    [1,   nu,  0],
    [nu,  1,   0],
    [0,   0,   (1 - nu) / 2]
])

# [4] Assemble system
K = np.zeros((Nnode*dofs_per_node, Nnode*dofs_per_node))
f = np.zeros(Nnode*dofs_per_node)
b = np.array([0, 0])  # No body force

for cell in range(Nel):
    cell_matrix = np.zeros((8, 8))
    cell_rhs    = np.zeros(8)
    C = node_position[elemental_node_idx[cell], :]
    for q1 in range(Ngp):
        for q2 in range(Ngp):
            N = Q1_2d_shapefun_value(gp[q1], gp[q2])
            B, detJ = Q1_2d_shapefun_sym_grad(gp[q1], gp[q2], C)
            JxW = detJ * w[q1] * w[q2]
            for node in range(4):
                cell_rhs[2 * node]     += JxW * N[node] * b[0]
                cell_rhs[2 * node + 1] += JxW * N[node] * b[1]
            for node_i in range(4):
                for node_j in range(4):
                    Bi = B[:, 2 * node_i : 2 * node_i + 2]
                    Bj = B[:, 2 * node_j : 2 * node_j + 2]
                    k_local = JxW * (Bi.T @ D @ Bj)
                    cell_matrix[2*node_i:2*node_i+2, 2*node_j:2*node_j+2] += k_local
    # Assembly into global system
    x_idx = 2 * elemental_node_idx[cell]
    y_idx = 2 * elemental_node_idx[cell] + 1
    aidx = np.empty(8, dtype=int)
    for ii in range(4):
        aidx[2 * ii]     = x_idx[ii]
        aidx[2 * ii + 1] = y_idx[ii]
    K[np.ix_(aidx, aidx)] += cell_matrix
    f[aidx] += cell_rhs

# [5] Neumann BC (distributed load on top edge)
Nbc = np.zeros(Nnode*dofs_per_node)
Nbc_node = boundary_node_idx['N']
belem_idx = boundary_element_idx['N']
for face in range(len(belem_idx)):
    current_element = belem_idx[face]
    current_elemental_node_idx = elemental_node_idx[current_element]
    C = node_position[current_elemental_node_idx, :]
    mask = np.isin(current_elemental_node_idx, Nbc_node)
    current_face_node_idx = current_elemental_node_idx[mask]
    C_face = node_position[current_face_node_idx, :]
    C_face_1d = C_face[:, 0]
    Nnodes = len(current_face_node_idx)
    face_rhs = np.zeros(Nnodes * dofs_per_node)
    for q in range(Ngp):
        N = Q1_2d_shapefun_value(gp[q], 1)
        N_local = N[mask]
        JxW = np.abs((C_face_1d[-1] - C_face_1d[0]) / 2) * w[q]
        for node in range(Nnodes):
            face_rhs[2*node + 1] += JxW * N_local[node] * q_load   # Only y-direction
    x_idx = 2 * current_face_node_idx
    y_idx = 2 * current_face_node_idx + 1
    aidx = np.empty(Nnodes * dofs_per_node, dtype=int)
    for ii in range(Nnodes):
        aidx[2 * ii]     = x_idx[ii]
        aidx[2 * ii + 1] = y_idx[ii]
    Nbc[aidx] += face_rhs
f += Nbc

# [6] Solve system
d = solve_system(K, f, Dbc, Dbc_flags)

# [7] Postprocess: Find max deflection (at free end)
free_end_nodes = boundary_node_idx['E']
max_deflection = np.max(np.abs(d[2 * free_end_nodes + 1]))  # max vertical displacement at right end

print("Maximum vertical deflection at free end: {:.6e} m".format(max_deflection))

# [8] Maximum stress: Find max value of sigma_yy
max_stress = 0.0
for cell in range(Nel):
    C = node_position[elemental_node_idx[cell], :]
    for q1 in range(Ngp):
        for q2 in range(Ngp):
            B, detJ = Q1_2d_shapefun_sym_grad(gp[q1], gp[q2], C)
            idx = elemental_node_idx[cell]
            u_elem = np.zeros(8)
            for ni in range(4):
                u_elem[2*ni]     = d[2*idx[ni]]
                u_elem[2*ni + 1] = d[2*idx[ni]+1]
            strain = B @ u_elem
            stress = D @ strain
            max_stress = max(max_stress, np.abs(stress[1]))  # sigma_yy component
print("Maximum sigma_yy stress in domain: {:.6e} Pa".format(max_stress))

# [9] Compare with beam theory
I = (Ly**3)/12
beam_tip_deflection = (q_load * Lx**4) / (8 * E * I)
print("Beam theory tip deflection: {:.6e} m".format(beam_tip_deflection))
max_beam_stress = (q_load * Lx * Ly/2) / I
print("Beam theory maximum stress at fixed end: {:.6e} Pa".format(max_beam_stress))

# [10] Plot deformed mesh
scaling_factor = 8000
plt.figure(figsize=(8,3))
for i in range(Nel):
    idx = elemental_node_idx[i]
    node_x = node_position[idx, 0]
    node_y = node_position[idx, 1]
    node_dx = d[2 * idx]
    node_dy = d[2 * idx + 1]
    node_x_deformed = node_x + scaling_factor * node_dx
    node_y_deformed = node_y + scaling_factor * node_dy
    xx = np.concatenate((node_x, [node_x[0]]))
    yy = np.concatenate((node_y, [node_y[0]]))
    xx_def = np.concatenate((node_x_deformed, [node_x_deformed[0]]))
    yy_def = np.concatenate((node_y_deformed, [node_y_deformed[0]]))
    plt.plot(xx, yy, 'k-', linewidth=0.5)
    plt.plot(xx_def, yy_def, 'r-', linewidth=1)
plt.xlabel('x [m]')
plt.ylabel('y [m]')
plt.title('Deformed and undeformed mesh')
plt.show()
# After solution, plot FEM and analytical tip deflection along x
x_coords = node_position[:, 0]
y_coords = node_position[:, 1]

# Get deflection at nodes along top edge
top_nodes = boundary_node_idx['N']
sort_idx = np.argsort(x_coords[top_nodes]) # sort from left to right
x_top = x_coords[top_nodes][sort_idx]
u_fem_top = d[2 * top_nodes + 1][sort_idx]

# Analytical beam theory deflection along beam (at y = h)
def analytical_deflection(x_array):
    # For any x in [0,L]
    return q_load * x_array**2 * (6*Lx**2 - 4*Lx*x_array + x_array**2) / (24 * E * I)

u_beam = analytical_deflection(x_top)

# Plot
plt.figure(figsize=(8,4))
plt.plot(x_top, u_fem_top, 'ro-', label='FEM deflection (top edge)')
plt.plot(x_top, u_beam, 'b--', label='Analytical beam theory')
plt.title("Vertical Deflection along Beam (Top Edge)")
plt.xlabel("x [m]")
plt.ylabel("Vertical Deflection [m]")
plt.legend()
plt.grid(True)
plt.show()