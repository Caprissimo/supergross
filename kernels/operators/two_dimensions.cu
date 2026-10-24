extern "C" __global__ void apply_kinetic_operator(
    double2* h_psi,
    const double* px,
    const double* py,
    double mass_inv,
    double n_inv,
    unsigned int ny_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> ny_pow;
    unsigned int idx_y = idx & ((1u << ny_pow) - 1u);

    double factor = 0.5 * mass_inv *
        (px[idx_x] * px[idx_x] + py[idx_y] * py[idx_y]) * n_inv;

    h_psi[idx].x *= factor;
    h_psi[idx].y *= factor;
}
