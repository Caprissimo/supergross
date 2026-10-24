extern "C" __global__ void apply_kinetic_operator(
    double2* h_psi,
    const double* p,
    double mass_inv,
    double n_inv
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double factor = 0.5 * mass_inv * p[idx] * p[idx] * n_inv;

    h_psi[idx].x *= factor;
    h_psi[idx].y *= factor;
}
