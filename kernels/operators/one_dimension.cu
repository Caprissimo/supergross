extern "C" __global__ void apply_kinetic_operator(
    double2* h_psi,
    const double* p,
    double mass_inv,
    double velocity,
    double grid_size_inv
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double factor =
        (0.5 * mass_inv * p[idx] * p[idx] - velocity * p[idx]) * grid_size_inv;

    h_psi[idx].x *= factor;
    h_psi[idx].y *= factor;
}
