extern "C" __global__ void apply_rotating_operator_x(
    double2* h_psi,
    const double* px,
    const double* y,
    const double* z,
    double omega_y,
    double omega_z,
    double mass_inv,
    double size_x_inv,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double op = 0.5 * mass_inv * px[idx_x] * px[idx_x]
        + (omega_z * y[idx_y] - omega_y * z[idx_z]) * px[idx_x];
    double factor = op * size_x_inv;

    h_psi[idx].x *= factor;
    h_psi[idx].y *= factor;
}

extern "C" __global__ void add_rotating_operator_y(
    double2* psi,
    double2* h_psi,
    const double* x,
    const double* py,
    const double* z,
    double omega_x,
    double omega_z,
    double mass_inv,
    double size_y_inv,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = (idx >> size_y_pow) & ((1u << size_z_pow) - 1u);

    double op = 0.5 * mass_inv * py[idx_y] * py[idx_y]
        + (omega_x * z[idx_z] - omega_z * x[idx_x]) * py[idx_y];

    h_psi[idx].x = (h_psi[idx].x + op * psi[idx].x) * size_y_inv;
    h_psi[idx].y = (h_psi[idx].y + op * psi[idx].y) * size_y_inv;

    psi[idx].x *= size_y_inv;
    psi[idx].y *= size_y_inv;
}

extern "C" __global__ void add_rotating_operator_z(
    double2* psi,
    double2* h_psi,
    const double* x,
    const double* y,
    const double* pz,
    double omega_x,
    double omega_y,
    double mass_inv,
    double size_z_inv,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double op = 0.5 * mass_inv * pz[idx_z] * pz[idx_z]
        + (omega_y * x[idx_x] - omega_x * y[idx_y]) * pz[idx_z];

    h_psi[idx].x = (h_psi[idx].x + op * psi[idx].x) * size_z_inv;
    h_psi[idx].y = (h_psi[idx].y + op * psi[idx].y) * size_z_inv;

    psi[idx].x *= size_z_inv;
    psi[idx].y *= size_z_inv;
}

__device__ unsigned int outer_plane_index(
    unsigned int idx,
    unsigned int middle_pow,
    unsigned int inner_pow
) {
    unsigned int outer = idx >> (middle_pow + inner_pow);
    unsigned int inner = idx & ((1u << inner_pow) - 1u);
    return (outer << inner_pow) | inner;
}

__device__ uint2 rotating_indices_x(
    unsigned int idx, unsigned int size_y_pow, unsigned int size_z_pow
) {
    unsigned int xy = idx >> size_z_pow;
    unsigned int xz = outer_plane_index(idx, size_y_pow, size_z_pow);
    return make_uint2(xy, xz);
}

__device__ uint2 rotating_indices_y(
    unsigned int idx, unsigned int size_y_pow, unsigned int size_z_pow
) {
    // In (x,py,z)-space the storage is xzy
    unsigned int xy = outer_plane_index(idx, size_z_pow, size_y_pow);
    unsigned int zy = idx & ((1u << (size_y_pow + size_z_pow)) - 1u);
    return make_uint2(xy, zy);
}

__device__ uint2 rotating_indices_z(
    unsigned int idx, unsigned int size_y_pow, unsigned int size_z_pow
) {
    unsigned int xz = outer_plane_index(idx, size_y_pow, size_z_pow);
    unsigned int yz = idx & ((1u << (size_y_pow + size_z_pow)) - 1u);
    return make_uint2(xz, yz);
}
