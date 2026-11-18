extern "C" __global__ void apply_rotating_step_x(
    double2* psi,
    const double* px,
    const double* y,
    double step,
    double omega,
    double mass_inv,
    double size_x_inv,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    double op = 0.5 * mass_inv * px[idx_x] * px[idx_x]
        + omega * y[idx_y] * px[idx_x];
    double factor = exp(-step * op) * size_x_inv;

    psi[idx].x *= factor;
    psi[idx].y *= factor;
}

extern "C" __global__ void apply_rotating_step_y(
    double2* psi,
    const double* x,
    const double* py,
    double step,
    double omega,
    double mass_inv,
    double size_y_inv,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    double op = 0.5 * mass_inv * py[idx_y] * py[idx_y]
        - omega * x[idx_x] * py[idx_y];
    double factor = exp(-step * op) * size_y_inv;

    psi[idx].x *= factor;
    psi[idx].y *= factor;
}
