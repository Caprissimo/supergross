extern "C" __global__ void apply_rotating_step(
    double2* psi,
    const double* op
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    psi[idx].x *= op[idx];
    psi[idx].y *= op[idx];
}

extern "C" __global__ void apply_rotating_step_complex(
    double2* psi,
    const double2* op
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    psi[idx] = apply_rotating_factor(psi[idx], op[idx]);
}
