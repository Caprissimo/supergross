__TRAP_POTENTIAL_1__

__TRAP_POTENTIAL_2__

__INTERACTION_POTENTIAL_1__

__INTERACTION_POTENTIAL_2__

extern "C" __global__ void add_gp_potential(
    const double2* psi1,
    const double2* psi2,
    double2* h_psi,
    const double* x,
    const double* y,
    const double* z,
    double time,
    bool first,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double density1 = psi1[idx].x * psi1[idx].x + psi1[idx].y * psi1[idx].y;
    double density2 = psi2[idx].x * psi2[idx].x + psi2[idx].y * psi2[idx].y;
    double potential = first
        ? v_ext1(x[idx_x], y[idx_y], z[idx_z], time) + v_int1(density1, density2, time)
        : v_ext2(x[idx_x], y[idx_y], z[idx_z], time) + v_int2(density1, density2, time);
    double2 psi = first ? psi1[idx] : psi2[idx];

    h_psi[idx].x += potential * psi.x;
    h_psi[idx].y += potential * psi.y;
}
