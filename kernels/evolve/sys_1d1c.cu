__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

extern "C" __global__ void apply_position_step(
    double2* psi,
    const double* x,
    double step,
    double time
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double2 value = psi[idx];
    double density = value.x * value.x + value.y * value.y;
    double potential = v_ext(x[idx], time) + v_int(density, time);
    double2 op;
    sincos(-step * potential, &op.y, &op.x);

    psi[idx].x = value.x * op.x - value.y * op.y;
    psi[idx].y = value.x * op.y + value.y * op.x;
}

extern "C" __global__ void apply_momentum_step(
    double2* psi,
    const double2* kinetic_operator
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double2 value = psi[idx];
    double2 op = kinetic_operator[idx];
    psi[idx].x = value.x * op.x - value.y * op.y;
    psi[idx].y = value.x * op.y + value.y * op.x;
}
