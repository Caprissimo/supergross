__TRAP_POTENTIAL_1__

__TRAP_POTENTIAL_2__

__INTERACTION_POTENTIAL_1__

__INTERACTION_POTENTIAL_2__

extern "C" __global__ void add_gpe_potential(
    const double2* psi1,
    double2* h_psi,
    const double* x,
    double time,
    const double* unweighted_norm,
    double target_unweighted_norm
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // TODO
}
