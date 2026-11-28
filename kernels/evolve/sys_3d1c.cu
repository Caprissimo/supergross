__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

extern "C" __global__ void apply_position_step(
    double2* psi,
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

    double2 value = psi[idx];
    double density = value.x * value.x + value.y * value.y;
    double potential = v_ext(x[idx_x], y[idx_y], z[idx_z], time) + v_int(density, time);
    double2 op;
    sincos(-step * potential, &op.y, &op.x);

    psi[idx].x = value.x * op.x - value.y * op.y;
    psi[idx].y = value.x * op.y + value.y * op.x;
}

extern "C" __global__ void apply_position_step_ddi(
    double2* psi,
    const double2* phi,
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

    double2 value = psi[idx];
    double density = value.x * value.x + value.y * value.y;
    double potential = v_ext(x[idx_x], y[idx_y], z[idx_z], time) + v_int(density, time)
                     + phi[idx].x;
    double2 op;
    sincos(-step * potential, &op.y, &op.x);

    psi[idx].x = value.x * op.x - value.y * op.y;
    psi[idx].y = value.x * op.y + value.y * op.x;
}

extern "C" __global__ void apply_momentum_step(
    double2* psi,
    const double2* op_x,
    const double2* op_y,
    const double2* op_z,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double2 Tx = op_x[idx_x];
    double2 Ty = op_y[idx_y];
    double2 Tz = op_z[idx_z];
    double2 Txy;
    Txy.x = Tx.x * Ty.x - Tx.y * Ty.y;
    Txy.y = Tx.x * Ty.y + Tx.y * Ty.x;
    double2 op;
    op.x = Txy.x * Tz.x - Txy.y * Tz.y;
    op.y = Txy.x * Tz.y + Txy.y * Tz.x;
    double2 value = psi[idx];

    psi[idx].x = value.x * op.x - value.y * op.y;
    psi[idx].y = value.x * op.y + value.y * op.x;
}
