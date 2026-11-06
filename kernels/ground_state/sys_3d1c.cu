__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

extern "C" __global__ void build_and_apply_position_step(
    double2* psi,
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

    double density = psi[idx].x * psi[idx].x + psi[idx].y * psi[idx].y;
    double op = v_ext(x[idx_x], y[idx_y], z[idx_z], time) + v_int(density, time);
    op = exp(-step * op);
    workspace[idx].x = op;

    psi[idx].x *= op;
    psi[idx].y *= op;
}

extern "C" __global__ void build_and_apply_position_step_ddi(
    double2* psi,
    double2* workspace,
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

    double density = psi[idx].x * psi[idx].x + psi[idx].y * psi[idx].y;
    double op = v_ext(x[idx_x], y[idx_y], z[idx_z], time) + v_int(density, time)
              + phi[idx].x;
    op = exp(-step * op);
    workspace[idx].x = op;

    psi[idx].x *= op;
    psi[idx].y *= op;
}

extern "C" __global__ void apply_momentum_step(
    double2* psi,
    const double* op_x,
    const double* op_y,
    const double* op_z,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double factor = op_x[idx_x] * op_y[idx_y] * op_z[idx_z];

    psi[idx].x *= factor;
    psi[idx].y *= factor;
}
