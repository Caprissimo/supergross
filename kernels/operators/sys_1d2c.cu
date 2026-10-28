__TRAP_POTENTIAL_1__

__TRAP_POTENTIAL_2__

__INTERACTION_POTENTIAL_1__

__INTERACTION_POTENTIAL_2__

extern "C" __global__ void add_gp_potential(
    const double2* psi1,
    const double2* psi2,
    double2* h_psi,
    const double* x,
    double time,
    bool first
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double density1 = psi1[idx].x * psi1[idx].x + psi1[idx].y * psi1[idx].y;
    double density2 = psi2[idx].x * psi2[idx].x + psi2[idx].y * psi2[idx].y;
    double potential = first
        ? v_ext1(x[idx], time) + v_int1(density1, density2, time)
        : v_ext2(x[idx], time) + v_int2(density1, density2, time);
    double2 psi = first ? psi1[idx] : psi2[idx];

    h_psi[idx].x += potential * psi.x;
    h_psi[idx].y += potential * psi.y;
}
