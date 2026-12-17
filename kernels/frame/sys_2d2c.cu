extern "C" __global__ void apply_rotating_step(
    double2* psi1,
    double2* psi2,
    const double* op1,
    const double* op2
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    psi1[idx].x *= op1[idx];
    psi1[idx].y *= op1[idx];
    psi2[idx].x *= op2[idx];
    psi2[idx].y *= op2[idx];
}

extern "C" __global__ void apply_rotating_step_complex(
    double2* psi1,
    double2* psi2,
    const double2* op1,
    const double2* op2
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    psi1[idx] = apply_rotating_factor(psi1[idx], op1[idx]);
    psi2[idx] = apply_rotating_factor(psi2[idx], op2[idx]);
}
