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
    double step,
    double time
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double2 value1 = psi1[idx];
    double2 value2 = psi2[idx];
    double density1 = value1.x * value1.x + value1.y * value1.y;
    double density2 = value2.x * value2.x + value2.y * value2.y;
    double potential1 = v_ext1(x[idx], time) + v_int1(density1, density2, time);
    double potential2 = v_ext2(x[idx], time) + v_int2(density1, density2, time);
    double2 op1, op2;
    sincos(-step * potential1, &op1.y, &op1.x);
    sincos(-step * potential2, &op2.y, &op2.x);

    psi1[idx] = complex_product(value1, op1);
    psi2[idx] = complex_product(value2, op2);
}

extern "C" __global__ void apply_momentum_step(
    double2* psi1,
    double2* psi2,
    const double2* op1,
    const double2* op2
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    psi1[idx] = complex_product(psi1[idx], op1[idx]);
    psi2[idx] = complex_product(psi2[idx], op2[idx]);
}
