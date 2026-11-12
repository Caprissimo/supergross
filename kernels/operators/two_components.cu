extern "C" __global__ void apply_real_operator(
    double2* psi1,
    double2* psi2,
    const double2* workspace
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // The space-step operators for components 1 and 2 are stored in the real
    // and imaginary fields of workspace, respectively.
    double op1 = workspace[idx].x;
    double op2 = workspace[idx].y;

    psi1[idx].x *= op1;
    psi1[idx].y *= op1;
    psi2[idx].x *= op2;
    psi2[idx].y *= op2;
}
