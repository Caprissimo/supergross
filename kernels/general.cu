__device__ double block_sum(double value, double* shared) {
    unsigned int tid = threadIdx.x;
    shared[tid] = value;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            shared[tid] += shared[tid + stride];
        }
        __syncthreads();
    }

    double sum = shared[0];
    __syncthreads();

    return sum;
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

// residual_quantities[1] = <psi|Hpsi>
extern "C" __global__ void subtract_chemical_potential(
    const double2* psi,
    double2* h_psi,
    double unweighted_norm_sqr,
    const double* residual_quantities
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double mu = residual_quantities[1] / unweighted_norm_sqr;

    h_psi[idx].x -= mu * psi[idx].x;
    h_psi[idx].y -= mu * psi[idx].y;
}

// residual_quantities[0] = ||Hpsi||
// residual_quantities[2] = ||Hpsi - mu psi||
extern "C" __global__ void relative_residual(
    double* residual_quantities
) {
    if (!isfinite(residual_quantities[0]) || !isfinite(residual_quantities[1]) ||
        !isfinite(residual_quantities[2])) {
        residual_quantities[3] = nan("");
    } else {
        residual_quantities[3] = residual_quantities[0] == 0.0
            ? 0.0 : residual_quantities[2] / residual_quantities[0];
    }
}
