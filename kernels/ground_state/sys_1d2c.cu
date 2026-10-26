__TRAP_POTENTIAL_1__

__TRAP_POTENTIAL_2__

__INTERACTION_POTENTIAL_1__

__INTERACTION_POTENTIAL_2__

extern "C" __global__ void apply_position_step(
    double2* psi1,
    double2* psi2,
    const double* x,
    double step,
    double time,
    const double* unweighted_norm1,
    const double* unweighted_norm2,
    double target_unweighted_norm1,
    double target_unweighted_norm2,
    bool normalize
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double2 value1 = psi1[idx];
    double2 value2 = psi2[idx];
    if (normalize) {
        double factor1 = target_unweighted_norm1 / unweighted_norm1[0];
        value1.x *= factor1;
        value1.y *= factor1;
        double factor2 = target_unweighted_norm2 / unweighted_norm2[0];
        value2.x *= factor2;
        value2.y *= factor2;
    }
    double density1 = value1.x * value1.x + value1.y * value1.y;
    double density2 = value2.x * value2.x + value2.y * value2.y;
    double op1 = v_ext1(x[idx], time) + v_int1(density1, density2, time);
    op1 = exp(-step * op1);
    double op2 = v_ext2(x[idx], time) + v_int2(density1, density2, time);
    op2 = exp(-step * op2);

    value1.x *= op1;
    value1.y *= op1;
    psi1[idx] = value1;
    value2.x *= op2;
    value2.y *= op2;
    psi2[idx] = value2;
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
