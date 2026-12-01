__TRAP_POTENTIAL_1__

__TRAP_POTENTIAL_2__

__INTERACTION_POTENTIAL_1__

__INTERACTION_POTENTIAL_2__

__device__ double2 complex_product(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

extern "C" __global__ void apply_position_step(
    double2* psi1,
    double2* psi2,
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

    double2 value1 = psi1[idx];
    double2 value2 = psi2[idx];
    double density1 = value1.x * value1.x + value1.y * value1.y;
    double density2 = value2.x * value2.x + value2.y * value2.y;
    double potential1 = v_ext1(x[idx_x], y[idx_y], z[idx_z], time)
        + v_int1(density1, density2, time);
    double potential2 = v_ext2(x[idx_x], y[idx_y], z[idx_z], time)
        + v_int2(density1, density2, time);
    double2 op1, op2;
    sincos(-step * potential1, &op1.y, &op1.x);
    sincos(-step * potential2, &op2.y, &op2.x);

    psi1[idx] = complex_product(value1, op1);
    psi2[idx] = complex_product(value2, op2);
}

extern "C" __global__ void apply_momentum_step(
    double2* psi1,
    double2* psi2,
    const double2* op1_x,
    const double2* op1_y,
    const double2* op1_z,
    const double2* op2_x,
    const double2* op2_y,
    const double2* op2_z,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double2 op1 = complex_product(
        complex_product(op1_x[idx_x], op1_y[idx_y]), op1_z[idx_z]
    );
    double2 op2 = complex_product(
        complex_product(op2_x[idx_x], op2_y[idx_y]), op2_z[idx_z]
    );
    psi1[idx] = complex_product(psi1[idx], op1);
    psi2[idx] = complex_product(psi2[idx], op2);
}
