__device__ double2 apply_rotating_phase(double2 value, double phase, double size_inv) {
    double2 op;
    sincos(phase, &op.y, &op.x);
    return make_double2(
        (value.x * op.x - value.y * op.y) * size_inv,
        (value.x * op.y + value.y * op.x) * size_inv
    );
}

extern "C" __global__ void apply_rotating_step_x(
    double2* psi1,
    double2* psi2,
    const double* px,
    const double* y,
    const double* z,
    double step,
    double omega_y,
    double omega_z,
    double mass_inv1,
    double mass_inv2,
    double size_x_inv,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double rotation = (omega_z * y[idx_y] - omega_y * z[idx_z]) * px[idx_x];
    double op1 = 0.5 * mass_inv1 * px[idx_x] * px[idx_x] + rotation;
    double op2 = 0.5 * mass_inv2 * px[idx_x] * px[idx_x] + rotation;
    psi1[idx] = apply_rotating_phase(psi1[idx], -step * op1, size_x_inv);
    psi2[idx] = apply_rotating_phase(psi2[idx], -step * op2, size_x_inv);
}

extern "C" __global__ void apply_rotating_step_y(
    double2* psi1,
    double2* psi2,
    const double* x,
    const double* py,
    const double* z,
    double step,
    double omega_x,
    double omega_z,
    double mass_inv1,
    double mass_inv2,
    double size_y_inv,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = (idx >> size_y_pow) & ((1u << size_z_pow) - 1u);

    double rotation = (omega_x * z[idx_z] - omega_z * x[idx_x]) * py[idx_y];
    double op1 = 0.5 * mass_inv1 * py[idx_y] * py[idx_y] + rotation;
    double op2 = 0.5 * mass_inv2 * py[idx_y] * py[idx_y] + rotation;
    psi1[idx] = apply_rotating_phase(psi1[idx], -step * op1, size_y_inv);
    psi2[idx] = apply_rotating_phase(psi2[idx], -step * op2, size_y_inv);
}

extern "C" __global__ void apply_rotating_step_z(
    double2* psi1,
    double2* psi2,
    const double* x,
    const double* y,
    const double* pz,
    double step,
    double omega_x,
    double omega_y,
    double mass_inv1,
    double mass_inv2,
    double size_z_inv,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double rotation = (omega_y * x[idx_x] - omega_x * y[idx_y]) * pz[idx_z];
    double op1 = 0.5 * mass_inv1 * pz[idx_z] * pz[idx_z] + rotation;
    double op2 = 0.5 * mass_inv2 * pz[idx_z] * pz[idx_z] + rotation;
    psi1[idx] = apply_rotating_phase(psi1[idx], -step * op1, size_z_inv);
    psi2[idx] = apply_rotating_phase(psi2[idx], -step * op2, size_z_inv);
}
