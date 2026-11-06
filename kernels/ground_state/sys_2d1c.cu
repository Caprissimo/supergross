__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

extern "C" __global__ void build_and_apply_position_step(
    double2* psi,
    double2* workspace,
    const double* x,
    const double* y,
    double step,
    double time,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    double density = psi[idx].x * psi[idx].x + psi[idx].y * psi[idx].y;
    double op = v_ext(x[idx_x], y[idx_y], time) + v_int(density, time);
    op = exp(-step * op);
    workspace[idx].x = op;

    psi[idx].x *= op;
    psi[idx].y *= op;
}

extern "C" __global__ void apply_momentum_step(
    double2* psi,
    const double* op_x,
    const double* op_y,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    double factor = op_x[idx_x] * op_y[idx_y];

    psi[idx].x *= factor;
    psi[idx].y *= factor;
}
