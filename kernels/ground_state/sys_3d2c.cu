__TRAP_POTENTIAL_1__

__TRAP_POTENTIAL_2__

__INTERACTION_POTENTIAL_1__

__INTERACTION_POTENTIAL_2__

extern "C" __global__ void build_and_apply_position_step(
    double2* psi1,
    double2* psi2,
    double2* workspace,
    const double* x,
    const double* y,
    const double* z,
    double step,
    double time,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double density1 = psi1[idx].x * psi1[idx].x + psi1[idx].y * psi1[idx].y;
    double density2 = psi2[idx].x * psi2[idx].x + psi2[idx].y * psi2[idx].y;
    double op1 = v_ext1(x[idx_x], y[idx_y], z[idx_z], time) + v_int1(density1, density2, time);
    op1 = exp(-step * op1);
    double op2 = v_ext2(x[idx_x], y[idx_y], z[idx_z], time) + v_int2(density1, density2, time);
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
    const double* op1_x,
    const double* op1_y,
    const double* op1_z,
    const double* op2_x,
    const double* op2_y,
    const double* op2_z,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double factor1 = op1_x[idx_x] * op1_y[idx_y] * op1_z[idx_z];
    double factor2 = op2_x[idx_x] * op2_y[idx_y] * op2_z[idx_z];

    psi1[idx].x *= factor1;
    psi1[idx].y *= factor1;
    psi2[idx].x *= factor2;
    psi2[idx].y *= factor2;
}
