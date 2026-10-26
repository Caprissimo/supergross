__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

extern "C" __global__ void apply_position_step(
    double2* psi,
    const double* x,
    const double* y,
    const double* z,
    double step,
    double time,
    const double* unweighted_norm,
    double target_unweighted_norm,
    bool normalize,
    unsigned int ny_pow,
    unsigned int nz_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (ny_pow + nz_pow);
    unsigned int idx_y = (idx >> nz_pow) & ((1u << ny_pow) - 1u);
    unsigned int idx_z = idx & ((1u << nz_pow) - 1u);

    double2 value = psi[idx];
    if (normalize) {
        double factor = target_unweighted_norm / unweighted_norm[0];
        value.x *= factor;
        value.y *= factor;
    }
    double density = value.x * value.x + value.y * value.y;
    double op = v_ext(x[idx_x], y[idx_y], z[idx_z], time) + v_int(density, time);
    op = exp(-step * op);

    value.x *= op;
    value.y *= op;
    psi[idx] = value;
}

extern "C" __global__ void apply_momentum_step(
    double2* psi,
    const double* op_x,
    const double* op_y,
    const double* op_z,
    unsigned int ny_pow,
    unsigned int nz_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (ny_pow + nz_pow);
    unsigned int idx_y = (idx >> nz_pow) & ((1u << ny_pow) - 1u);
    unsigned int idx_z = idx & ((1u << nz_pow) - 1u);

    double factor = op_x[idx_x] * op_y[idx_y] * op_z[idx_z];

    psi[idx].x *= factor;
    psi[idx].y *= factor;
}
