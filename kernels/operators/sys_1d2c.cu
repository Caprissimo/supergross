__TRAP_POTENTIAL_1__

__TRAP_POTENTIAL_2__

__INTERACTION_POTENTIAL_1__

__INTERACTION_POTENTIAL_2__

extern "C" __global__ void add_gpe_potential(
    const double2* psi1,
    const double2* psi2,
    double2* h_psi,
    const double* x,
    double time,
    const double* unweighted_norm1,
    const double* unweighted_norm2,
    double target_unweighted_norm1,
    double target_unweighted_norm2,
    bool first
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double2 value1 = psi1[idx];
    double2 value2 = psi2[idx];
    double factor1 = target_unweighted_norm1 / unweighted_norm1[0];
    double factor2 = target_unweighted_norm2 / unweighted_norm2[0];
    double density1 = (value1.x * value1.x + value1.y * value1.y)
        * factor1 * factor1;
    double density2 = (value2.x * value2.x + value2.y * value2.y)
        * factor2 * factor2;
    double potential = first
        ? v_ext1(x[idx], time) + v_int1(density1, density2, time)
        : v_ext2(x[idx], time) + v_int2(density1, density2, time);
    double2 value = first ? value1 : value2;

    h_psi[idx].x += potential * value.x;
    h_psi[idx].y += potential * value.y;
}
