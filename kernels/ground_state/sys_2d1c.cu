__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

extern "C" __global__ void apply_position_step(
    double2* psi,
    const double* x,
    const double* y,
    unsigned int ny_pow,
    double step,
    double time,
    const double* unweighted_norm,
    double target_unweighted_norm,
    bool normalize
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> ny_pow;
    unsigned int idx_y = idx & ((1u << ny_pow) - 1u);

    double2 value = psi[idx];
    if (normalize) {
        double factor = target_unweighted_norm / unweighted_norm[0];
        value.x *= factor;
        value.y *= factor;
    }
    double density = value.x * value.x + value.y * value.y;
    double op = v_ext(x[idx_x], y[idx_y], time) + v_int(density, time);
    op = exp(-step * op);

    value.x *= op;
    value.y *= op;
    psi[idx] = value;
}

extern "C" __global__ void apply_momentum_step(
    double2* psi,
    const double* op_x,
    const double* op_y,
    unsigned int ny_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> ny_pow;
    unsigned int idx_y = idx & ((1u << ny_pow) - 1u);

    double factor = op_x[idx_x] * op_y[idx_y];

    psi[idx].x *= factor;
    psi[idx].y *= factor;
}
