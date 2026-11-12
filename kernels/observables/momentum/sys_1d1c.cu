extern "C" __global__ void momentum_quantities(
    const double2* psi_p,
    const double* p,
    double* partials,
    unsigned int grid_size
) {
    extern __shared__ double shared[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double norm = 0.0;
    double momentum = 0.0;
    double momentum_sqr = 0.0;
    for (unsigned int i = idx; i < grid_size; i += blockDim.x * gridDim.x) {
        double density = psi_p[i].x * psi_p[i].x + psi_p[i].y * psi_p[i].y;
        norm += density;
        momentum += p[i] * density;
        momentum_sqr += p[i] * p[i] * density;
    }

    norm = block_sum(norm, shared);
    momentum = block_sum(momentum, shared);
    momentum_sqr = block_sum(momentum_sqr, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = norm;
        partials[gridDim.x + blockIdx.x] = momentum;
        partials[2 * gridDim.x + blockIdx.x] = momentum_sqr;
    }
}
