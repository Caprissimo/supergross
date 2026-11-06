__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

extern "C" __global__ void build_and_apply_position_step(
    double2* psi,
    double2* workspace,
    const double* x,
    double step,
    double time
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double density = psi[idx].x * psi[idx].x + psi[idx].y * psi[idx].y;
    double op = v_ext(x[idx], time) + v_int(density, time);
    op = exp(-step * op);
    workspace[idx].x = op;

    psi[idx].x *= op;
    psi[idx].y *= op;
}

extern "C" __global__ void apply_momentum_step(
    double2* psi,
    const double* op
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    psi[idx].x *= op[idx];
    psi[idx].y *= op[idx];
}
