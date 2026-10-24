__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

extern "C" __global__ void add_gpe_potential(
    const double2* psi,
    double2* h_psi,
    const double* x,
    const double* y,
    double time,
    const double* unweighted_norm,
    double target_unweighted_norm,
    unsigned int ny_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> ny_pow;
    unsigned int idx_y = idx & ((1u << ny_pow) - 1u);

    double2 value = psi[idx];
    double factor = target_unweighted_norm / unweighted_norm[0];
    value.x *= factor;
    value.y *= factor;

    double density = value.x * value.x + value.y * value.y;
    double potential = v_ext(x[idx_x], y[idx_y], time) + v_int(density, time);

    h_psi[idx].x += potential * psi[idx].x;
    h_psi[idx].y += potential * psi[idx].y;
}
