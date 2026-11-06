__TRAP_POTENTIAL_1__

__TRAP_POTENTIAL_2__

__INTERACTION_POTENTIAL_1__

__INTERACTION_POTENTIAL_2__

extern "C" __global__ void build_and_apply_position_step(
    double2* psi1,
    double2* psi2,
    double2* workspace,
    const double* x,
    double step,
    double time
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double density1 = psi1[idx].x * psi1[idx].x + psi1[idx].y * psi1[idx].y;
    double density2 = psi2[idx].x * psi2[idx].x + psi2[idx].y * psi2[idx].y;
    double op1 = v_ext1(x[idx], time) + v_int1(density1, density2, time);
    op1 = exp(-step * op1);
    double op2 = v_ext2(x[idx], time) + v_int2(density1, density2, time);
    op2 = exp(-step * op2);
    workspace[idx].x = op1;
    workspace[idx].y = op2;

    psi1[idx].x *= op1;
    psi1[idx].y *= op1;
    psi2[idx].x *= op2;
    psi2[idx].y *= op2;
}

extern "C" __global__ void apply_momentum_step(
    double2* psi1,
    double2* psi2,
    const double* op1,
    const double* op2
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    psi1[idx].x *= op1[idx];
    psi1[idx].y *= op1[idx];
    psi2[idx].x *= op2[idx];
    psi2[idx].y *= op2[idx];
}
