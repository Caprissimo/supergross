extern "C" __global__ void apply_operator(
    double2* psi,
    const double* op
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    psi[idx].x *= op[idx];
    psi[idx].y *= op[idx];
}
