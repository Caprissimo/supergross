__device__ double block_sum(double value, double* shared) {
    unsigned int lane = threadIdx.x % warpSize;
    unsigned int warp = threadIdx.x / warpSize;
    unsigned int warp_count = blockDim.x / warpSize;

    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    if (lane == 0) shared[warp] = value;
    __syncthreads();

    if (warp == 0) {
        value = lane < warp_count ? shared[lane] : 0.0;
        for (unsigned int offset = warp_count / 2; offset > 0; offset /= 2) {
            value += __shfl_down_sync(0xffffffff, value, offset);
        }
    }

    __syncthreads();
    return value;
}

extern "C" __global__ void reduce_sums(
    const double* partials,
    double* results,
    unsigned int partial_count,
    double measure
) {
    extern __shared__ double shared[];

    double sum = 0.0;
    for (unsigned int i = threadIdx.x; i < partial_count; i += blockDim.x) {
        sum += partials[blockIdx.x * partial_count + i];
    }

    sum = block_sum(sum, shared);
    if (threadIdx.x == 0) {
        results[blockIdx.x] = sum * measure;
    }
}

extern "C" __global__ void norm_sqr_partials(
    const double2* psi,
    double* partials,
    unsigned int grid_size
) {
    extern __shared__ double shared[];

    double sum = 0.0;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < grid_size; i += gridDim.x * blockDim.x) {
        double2 value = psi[i];
        sum += value.x * value.x + value.y * value.y;
    }

    sum = block_sum(sum, shared);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}

extern "C" __global__ void normalize_component(
    double2* psi,
    const double* norm_sqr,
    double target_unweighted_norm,
    unsigned int* normalization_error
) {
    __shared__ double factor;
    if (threadIdx.x == 0) {
        double norm = sqrt(norm_sqr[0]);
        factor = target_unweighted_norm / norm;
        if (blockIdx.x == 0 && normalization_error[0] == 0) {
            if (!isfinite(norm) || norm <= 0.0) {
                normalization_error[0] = 1;
            } else if (!isfinite(factor) || factor <= 0.0) {
                normalization_error[0] = 2;
            }
        }
    }
    __syncthreads();

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    psi[idx].x *= factor;
    psi[idx].y *= factor;
}

extern "C" __global__ void build_kinetic_operator(
    const double* p,
    double* op,
    double step,
    double mass_inv,
    double velocity,
    double grid_size_inv
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    op[idx] = exp(
        -0.5 * step * mass_inv * p[idx] * p[idx] + velocity * step * p[idx]
    ) * grid_size_inv;
}

extern "C" __global__ void build_kinetic_operator_complex(
    const double* p,
    double2* op,
    double step,
    double mass_inv,
    double velocity,
    double grid_size_inv
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double2 op_i;
    sincos(
        -0.5 * step * mass_inv * p[idx] * p[idx] + velocity * step * p[idx],
        &op_i.y,
        &op_i.x
    );
    op[idx].x = op_i.x * grid_size_inv;
    op[idx].y = op_i.y * grid_size_inv;
}

extern "C" __global__ void h_psi_norm_sqr_and_overlap_partials(
    const double2* psi,
    const double2* h_psi,
    double* partials,
    unsigned int grid_size
) {
    extern __shared__ double shared[];

    double norm_sqr = 0.0;
    double overlap = 0.0;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
         i < grid_size; i += gridDim.x * blockDim.x) {
        double2 h = h_psi[i];
        double2 p = psi[i];
        norm_sqr += h.x * h.x + h.y * h.y;
        overlap += p.x * h.x + p.y * h.y;
    }

    norm_sqr = block_sum(norm_sqr, shared);
    overlap = block_sum(overlap, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = norm_sqr;
        partials[gridDim.x + blockIdx.x] = overlap;
    }
}

extern "C" __global__ void subtract_chemical_potential(
    const double2* psi,
    double2* h_psi,
    double unweighted_norm_sqr,
    const double* h_psi_norm_sqr_and_overlap,
    double* residual
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Save ||Hpsi||^2 in the device residual buffer
    if (idx == 0) *residual = sqrt(h_psi_norm_sqr_and_overlap[0]);
    double mu = h_psi_norm_sqr_and_overlap[1] / unweighted_norm_sqr;

    h_psi[idx].x -= mu * psi[idx].x;
    h_psi[idx].y -= mu * psi[idx].y;
}

extern "C" __global__ void relative_residual(
    const double* residual_norm_sqr,
    double* residual
) {
    double h_psi_norm = *residual;
    if (!isfinite(h_psi_norm) || !isfinite(*residual_norm_sqr)) {
        *residual = nan("");
    } else {
        *residual = h_psi_norm == 0.0
            ? 0.0 : sqrt(*residual_norm_sqr) / h_psi_norm;
    }
}
