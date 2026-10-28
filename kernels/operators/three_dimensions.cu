extern "C" __global__ void apply_kinetic_operator(
    double2* h_psi,
    const double* px,
    const double* py,
    const double* pz,
    double mass_inv,
    double grid_size_inv,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double factor = 0.5 * mass_inv *
        (px[idx_x] * px[idx_x] + py[idx_y] * py[idx_y] + pz[idx_z] * pz[idx_z]) * grid_size_inv;

    h_psi[idx].x *= factor;
    h_psi[idx].y *= factor;
}
