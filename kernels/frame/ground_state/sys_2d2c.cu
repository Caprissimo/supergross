extern "C" __global__ void apply_rotating_step_x(
    double2* psi1,
    double2* psi2,
    const double* px,
    const double* y,
    double step,
    double omega,
    double mass_inv1,
    double mass_inv2,
    double size_x_inv,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    double rotation = omega * y[idx_y] * px[idx_x];
    double op1 = 0.5 * mass_inv1 * px[idx_x] * px[idx_x] + rotation;
    double op2 = 0.5 * mass_inv2 * px[idx_x] * px[idx_x] + rotation;
    double factor1 = exp(-step * op1) * size_x_inv;
    double factor2 = exp(-step * op2) * size_x_inv;

    psi1[idx].x *= factor1;
    psi1[idx].y *= factor1;
    psi2[idx].x *= factor2;
    psi2[idx].y *= factor2;
}

extern "C" __global__ void apply_rotating_step_y(
    double2* psi1,
    double2* psi2,
    const double* x,
    const double* py,
    double step,
    double omega,
    double mass_inv1,
    double mass_inv2,
    double size_y_inv,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    double rotation = omega * x[idx_x] * py[idx_y];
    double op1 = 0.5 * mass_inv1 * py[idx_y] * py[idx_y] - rotation;
    double op2 = 0.5 * mass_inv2 * py[idx_y] * py[idx_y] - rotation;
    double factor1 = exp(-step * op1) * size_y_inv;
    double factor2 = exp(-step * op2) * size_y_inv;

    psi1[idx].x *= factor1;
    psi1[idx].y *= factor1;
    psi2[idx].x *= factor2;
    psi2[idx].y *= factor2;
}
