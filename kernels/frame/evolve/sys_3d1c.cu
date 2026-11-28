extern "C" __global__ void apply_rotating_step_x(
    double2* psi,
    const double* px,
    const double* y,
    const double* z,
    double step,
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

    double generator = 0.5 * mass_inv * px[idx_x] * px[idx_x]
        + (omega_z * y[idx_y] - omega_y * z[idx_z]) * px[idx_x];
    double2 op;
    sincos(-step * generator, &op.y, &op.x);
    double2 value = psi[idx];

    psi[idx].x = (value.x * op.x - value.y * op.y) * size_x_inv;
    psi[idx].y = (value.x * op.y + value.y * op.x) * size_x_inv;
}

extern "C" __global__ void apply_rotating_step_y(
    double2* psi,
    const double* x,
    const double* py,
    const double* z,
    double step,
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

    double generator = 0.5 * mass_inv * py[idx_y] * py[idx_y]
        + (omega_x * z[idx_z] - omega_z * x[idx_x]) * py[idx_y];
    double2 op;
    sincos(-step * generator, &op.y, &op.x);
    double2 value = psi[idx];

    psi[idx].x = (value.x * op.x - value.y * op.y) * size_y_inv;
    psi[idx].y = (value.x * op.y + value.y * op.x) * size_y_inv;
}

extern "C" __global__ void apply_rotating_step_z(
    double2* psi,
    const double* x,
    const double* y,
    const double* pz,
    double step,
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

    double generator = 0.5 * mass_inv * pz[idx_z] * pz[idx_z]
        + (omega_y * x[idx_x] - omega_x * y[idx_y]) * pz[idx_z];
    double2 op;
    sincos(-step * generator, &op.y, &op.x);
    double2 value = psi[idx];

    psi[idx].x = (value.x * op.x - value.y * op.y) * size_z_inv;
    psi[idx].y = (value.x * op.y + value.y * op.x) * size_z_inv;
}
