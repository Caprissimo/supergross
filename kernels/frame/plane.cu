__device__ double2 rotating_phases(
    unsigned int idx,
    const double* a,
    const double* b,
    const double* pa,
    const double* pb,
    double step,
    double omega,
    double mass_inv,
    unsigned int size_b_pow
) {
    unsigned int idx_a = idx >> size_b_pow;
    unsigned int idx_b = idx & ((1u << size_b_pow) - 1u);

    double factor_a = 0.5 * mass_inv * pa[idx_a] * pa[idx_a]
        + omega * b[idx_b] * pa[idx_a];
    double factor_b = 0.5 * mass_inv * pb[idx_b] * pb[idx_b]
        - omega * a[idx_a] * pb[idx_b];
    return make_double2(-step * factor_a, -step * factor_b);
}

__device__ unsigned int first_factor_index(
    unsigned int idx,
    unsigned int size_b_pow,
    unsigned int transpose_stride
) {
    if (transpose_stride == 0) return idx;

    unsigned int idx_a = idx >> size_b_pow;
    unsigned int idx_b = idx & ((1u << size_b_pow) - 1u);
    return idx_b * transpose_stride + idx_a;
}

extern "C" __global__ void build_rotating_operator(
    const double* a,
    const double* b,
    const double* pa,
    const double* pb,
    double* op_a,
    double* op_b,
    double step,
    double omega,
    double mass_inv,
    double scale_a,
    double scale_b,
    unsigned int size_b_pow,
    unsigned int transpose_stride
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int first = first_factor_index(idx, size_b_pow, transpose_stride);
    double2 phase = rotating_phases(
        idx, a, b, pa, pb, step, omega, mass_inv, size_b_pow
    );

    op_a[first] = exp(phase.x) * scale_a;
    op_b[idx] = exp(phase.y) * scale_b;
}

extern "C" __global__ void build_rotating_operator_complex(
    const double* a,
    const double* b,
    const double* pa,
    const double* pb,
    double2* op_a,
    double2* op_b,
    double step,
    double omega,
    double mass_inv,
    double scale_a,
    double scale_b,
    unsigned int size_b_pow,
    unsigned int transpose_stride
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int first = first_factor_index(idx, size_b_pow, transpose_stride);
    double2 phase = rotating_phases(
        idx, a, b, pa, pb, step, omega, mass_inv, size_b_pow
    );

    double2 factor_a, factor_b;
    sincos(phase.x, &factor_a.y, &factor_a.x);
    sincos(phase.y, &factor_b.y, &factor_b.x);
    op_a[first] = make_double2(factor_a.x * scale_a, factor_a.y * scale_a);
    op_b[idx] = make_double2(factor_b.x * scale_b, factor_b.y * scale_b);
}

__device__ double2 apply_rotating_factor(double2 value, double2 factor) {
    return make_double2(
        value.x * factor.x - value.y * factor.y,
        value.x * factor.y + value.y * factor.x
    );
}
