extern "C" __global__ void angular_momentum(
    const double2* psi,
    const double* r,
    const double* p,
    double* partials,
    unsigned int grid_size,
    unsigned int size_y_pow,
    bool momentum_x
) {
    extern __shared__ double shared[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double angular_momentum = 0.0;
    for (unsigned int i = idx; i < grid_size; i += blockDim.x * gridDim.x) {
        unsigned int idx_x = i >> size_y_pow;
        unsigned int idx_y = i & ((1u << size_y_pow) - 1u);
        unsigned int idx_r = momentum_x ? idx_y : idx_x;
        unsigned int idx_p = momentum_x ? idx_x : idx_y;

        double density = psi[i].x * psi[i].x + psi[i].y * psi[i].y;
        angular_momentum += r[idx_r] * p[idx_p] * density;
    }

    angular_momentum = block_sum(angular_momentum, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = angular_momentum;
    }
}
