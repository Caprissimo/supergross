extern "C" __global__ void apply_kinetic_operator(
    double2* h_psi,
    const double* px,
    const double* py,
    double mass_inv,
    double n_inv,
    unsigned int ny_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int ix = idx >> ny_pow;
    unsigned int iy = idx & ((1 << ny_pow) - 1);

    double factor = 0.5 * mass_inv * (px[ix] * px[ix] + py[iy] * py[iy]) * n_inv;

    h_psi[idx].x *= factor;
    h_psi[idx].y *= factor;
}
