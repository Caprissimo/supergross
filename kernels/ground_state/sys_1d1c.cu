__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

extern "C" __global__ void apply_position_step(
    double2* psi,
    const double* x,
    double step,
    double time,
    const double* unweighted_norm,
    double target_unweighted_norm,
    bool normalize
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double2 value = psi[idx];
    if (normalize) {
        double factor = target_unweighted_norm / unweighted_norm[0];
        value.x *= factor;
        value.y *= factor;
    }
    double density = value.x * value.x + value.y * value.y;
    double op = v_ext(x[idx], time) + v_int(density, time);
    op = exp(-step * op);

    value.x *= op;
    value.y *= op;
    psi[idx] = value;
}

extern "C" __global__ void apply_momentum_step(
    double2* psi,
    const double* op
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    psi[idx].x *= op[idx];
    psi[idx].y *= op[idx];
}
