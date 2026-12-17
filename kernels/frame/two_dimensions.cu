extern "C" __global__ void apply_rotating_operator_x(
    double2* h_psi,
    const double* px,
    const double* y,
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
    double factor = op * size_x_inv;

    h_psi[idx].x *= factor;
    h_psi[idx].y *= factor;
}

extern "C" __global__ void add_rotating_operator_y(
    double2* psi,
    double2* h_psi,
    const double* x,
    const double* py,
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

    h_psi[idx].x = (h_psi[idx].x + op * psi[idx].x) * size_y_inv;
    h_psi[idx].y = (h_psi[idx].y + op * psi[idx].y) * size_y_inv;

    psi[idx].x *= size_y_inv;
    psi[idx].y *= size_y_inv;
}

__device__ double2 rotating_phases(
    unsigned int idx,
    const double* x,
    const double* y,
    const double* px,
    const double* py,
    double step,
    double omega,
    double mass_inv,
    unsigned int size_y_pow
) {
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    double a = 0.5 * mass_inv * px[idx_x] * px[idx_x]
        + omega * y[idx_y] * px[idx_x];
    double b = 0.5 * mass_inv * py[idx_y] * py[idx_y]
        - omega * x[idx_x] * py[idx_y];
    return make_double2(-step * a, -step * b);
}

extern "C" __global__ void build_rotating_operator(
    const double* x,
    const double* y,
    const double* px,
    const double* py,
    double* op_x,
    double* op_y,
    double step,
    double omega,
    double mass_inv,
    double size_x_inv,
    double size_y_inv,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double2 phase = rotating_phases(
        idx, x, y, px, py, step, omega, mass_inv, size_y_pow
    );

    op_x[idx] = exp(phase.x) * size_x_inv;
    op_y[idx] = exp(phase.y) * size_y_inv;
}

extern "C" __global__ void build_rotating_operator_complex(
    const double* x,
    const double* y,
    const double* px,
    const double* py,
    double2* op_x,
    double2* op_y,
    double step,
    double omega,
    double mass_inv,
    double size_x_inv,
    double size_y_inv,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    double2 phase = rotating_phases(
        idx, x, y, px, py, step, omega, mass_inv, size_y_pow
    );

    double2 a, b;
    sincos(phase.x, &a.y, &a.x);
    sincos(phase.y, &b.y, &b.x);
    op_x[idx] = make_double2(a.x * size_x_inv, a.y * size_x_inv);
    op_y[idx] = make_double2(b.x * size_y_inv, b.y * size_y_inv);
}

__device__ double2 apply_rotating_factor(double2 value, double2 factor) {
    return make_double2(
        value.x * factor.x - value.y * factor.y,
        value.x * factor.y + value.y * factor.x
    );
}
