extern "C" __global__ void apply_real_operator(
    double2* psi,
    const double2* workspace
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double op = workspace[idx].x;

    psi[idx].x *= op;
    psi[idx].y *= op;
}
