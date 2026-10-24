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

    // TODO: Implement
}
