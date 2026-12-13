extern "C" __global__ void initialize_psi_gaussian_modes(
    double2* psi,
    const double* x,
    const double* y,
    unsigned int size_y_pow,
    double omega_x,
    double omega_y,
    const double* coefficients,
    const double* weight_ratios,
    unsigned long long coefficient_count
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    double x_i = x[idx_x];
    double y_i = y[idx_y];
    double2 term = make_double2(1.0, 0.0);
    double2 modes = make_double2(coefficients[0], 0.0);
    for (unsigned long long n = 1; n < coefficient_count; ++n) {
        double scaled_x = x_i * weight_ratios[n];
        double scaled_y = y_i * weight_ratios[n];
        term = make_double2(
            term.x * scaled_x - term.y * scaled_y,
            term.x * scaled_y + term.y * scaled_x
        );
        modes.x += term.x * coefficients[n];
        modes.y += term.y * coefficients[n];
    }

    double envelope = exp(-0.5 * (omega_x * x_i * x_i + omega_y * y_i * y_i));
    psi[idx] = make_double2(modes.x * envelope, modes.y * envelope);
}
