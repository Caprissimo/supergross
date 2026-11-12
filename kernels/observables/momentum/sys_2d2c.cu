extern "C" __global__ void momentum_quantities(
    const double2* psi_p,
    const double* px,
    const double* py,
    double* partials,
    unsigned int grid_size,
    unsigned int size_y_pow
) {
    extern __shared__ double shared[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double norm = 0.0;
    double momentum_x = 0.0;
    double momentum_y = 0.0;
    double momentum_x_sqr = 0.0;
    double momentum_y_sqr = 0.0;
    for (unsigned int i = idx; i < grid_size; i += blockDim.x * gridDim.x) {
        unsigned int idx_x = i >> size_y_pow;
        unsigned int idx_y = i & ((1u << size_y_pow) - 1u);
        double density = psi_p[i].x * psi_p[i].x + psi_p[i].y * psi_p[i].y;
        norm += density;
        momentum_x += px[idx_x] * density;
        momentum_y += py[idx_y] * density;
        momentum_x_sqr += px[idx_x] * px[idx_x] * density;
        momentum_y_sqr += py[idx_y] * py[idx_y] * density;
    }

    norm = block_sum(norm, shared);
    momentum_x = block_sum(momentum_x, shared);
    momentum_y = block_sum(momentum_y, shared);
    momentum_x_sqr = block_sum(momentum_x_sqr, shared);
    momentum_y_sqr = block_sum(momentum_y_sqr, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = norm;
        partials[gridDim.x + blockIdx.x] = momentum_x;
        partials[2 * gridDim.x + blockIdx.x] = momentum_y;
        partials[3 * gridDim.x + blockIdx.x] = momentum_x_sqr;
        partials[4 * gridDim.x + blockIdx.x] = momentum_y_sqr;
    }
}
