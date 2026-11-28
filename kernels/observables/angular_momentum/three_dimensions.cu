extern "C" __global__ void angular_momentum_axes(
    const double2* psi,
    const double* momentum,
    const double* positive_position,
    const double* negative_position,
    double* partials,
    unsigned int grid_size,
    unsigned int size_y_pow,
    unsigned int size_z_pow,
    unsigned int axis,
    double fft_weight
) {
    extern __shared__ double shared[];

    const unsigned int positive_axis = (axis + 1) % 3;
    const unsigned int negative_axis = (axis + 2) % 3;
    const unsigned int shifts[] = {size_y_pow + size_z_pow,
        axis == 1 ? 0u : size_z_pow,
        axis == 1 ? size_y_pow : 0u};
    const unsigned int masks[] = {
        ~0u,
        (1u << size_y_pow) - 1u,
        (1u << size_z_pow) - 1u,
    };
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double positive = 0.0;
    double negative = 0.0;
    for (unsigned int i = idx; i < grid_size; i += blockDim.x * gridDim.x) {
        unsigned int idx_p = (i >> shifts[axis]) & masks[axis];
        unsigned int idx_r_pos =
            (i >> shifts[negative_axis]) & masks[negative_axis];
        unsigned int idx_r_neg =
            (i >> shifts[positive_axis]) & masks[positive_axis];
        double density = psi[i].x * psi[i].x + psi[i].y * psi[i].y;
        double weight = momentum[idx_p] * density;
        positive += positive_position[idx_r_pos] * weight;
        negative -= negative_position[idx_r_neg] * weight;
    }

    positive = block_sum(positive, shared) * fft_weight;
    negative = block_sum(negative, shared) * fft_weight;
    if (threadIdx.x == 0) {
        double& positive_partial = partials[positive_axis * gridDim.x + blockIdx.x];
        double& negative_partial = partials[negative_axis * gridDim.x + blockIdx.x];

        positive_partial = axis == 0 ? positive : positive_partial + positive;
        negative_partial = axis == 2 ? negative_partial + negative : negative;
    }
}
