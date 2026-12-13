extern "C" __global__ void initialize_psi_gaussian_modes(
    double2* psi,
    const double* x,
    double omega,
    double length,
    const double* coefficients,
    unsigned long long coefficient_count
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    constexpr double tau = 6.283185307179586;
    double position = x[idx];
    double phase = tau * (position / length);
    double2 modes = make_double2(0.0, 0.0);
    for (unsigned long long n = 0; n < coefficient_count; ++n) {
        double2 mode;
        sincos(static_cast<double>(n) * phase, &mode.y, &mode.x);
        modes.x += coefficients[n] * mode.x;
        modes.y += coefficients[n] * mode.y;
    }

    double envelope = exp(-0.5 * omega * position * position);
    psi[idx] = make_double2(modes.x * envelope, modes.y * envelope);
}
