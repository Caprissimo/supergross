__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

extern "C" __global__ void apply_position_step(
    double2* psi,
    const double* x,
    const double* y,
    double step,
    double time,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    double2 value = psi[idx];
    double density = value.x * value.x + value.y * value.y;
    double potential = v_ext(x[idx_x], y[idx_y], time) + v_int(density, time);
    double2 op;
    sincos(-step * potential, &op.y, &op.x);

    psi[idx].x = value.x * op.x - value.y * op.y;
    psi[idx].y = value.x * op.y + value.y * op.x;
}

extern "C" __global__ void apply_momentum_step(
    double2* psi,
    const double2* op_x,
    const double2* op_y,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    double2 op_x_i = op_x[idx_x];
    double2 op_y_i = op_y[idx_y];
    double2 op;
    op.x = op_x_i.x * op_y_i.x - op_x_i.y * op_y_i.y;
    op.y = op_x_i.x * op_y_i.y + op_x_i.y * op_y_i.x;
    double2 value = psi[idx];

    psi[idx].x = value.x * op.x - value.y * op.y;
    psi[idx].y = value.x * op.y + value.y * op.x;
}
