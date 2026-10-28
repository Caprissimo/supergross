__TRAP_POTENTIAL_1__

__TRAP_POTENTIAL_2__

__INTERACTION_POTENTIAL_1__

__INTERACTION_POTENTIAL_2__

__INTERACTION_ENERGY_DENSITY__

extern "C" __global__ void position_quantities(
    const double2* psi1,
    const double2* psi2,
    const double* x,
    double* partials,
    unsigned int grid_size,
    double time
) {
    extern __shared__ double shared[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double norm1 = 0.0;
    double trap1 = 0.0;
    double interaction_potential1 = 0.0;
    double position1 = 0.0;
    double position_sqr1 = 0.0;
    double norm2 = 0.0;
    double trap2 = 0.0;
    double interaction_potential2 = 0.0;
    double position2 = 0.0;
    double position_sqr2 = 0.0;
    double interaction_energy = 0.0;
    for (unsigned int i = idx; i < grid_size; i += blockDim.x * gridDim.x) {
        double2 value1 = psi1[i];
        double2 value2 = psi2[i];
        double density1 = value1.x * value1.x + value1.y * value1.y;
        double density2 = value2.x * value2.x + value2.y * value2.y;
        norm1 += density1;
        trap1 += v_ext1(x[i], time) * density1;
        interaction_potential1 += v_int1(density1, density2, time) * density1;
        position1 += x[i] * density1;
        position_sqr1 += x[i] * x[i] * density1;
        norm2 += density2;
        trap2 += v_ext2(x[i], time) * density2;
        interaction_potential2 += v_int2(density1, density2, time) * density2;
        position2 += x[i] * density2;
        position_sqr2 += x[i] * x[i] * density2;
        interaction_energy += e_int(density1, density2, time);
    }

    norm1 = block_sum(norm1, shared);
    trap1 = block_sum(trap1, shared);
    interaction_potential1 = block_sum(interaction_potential1, shared);
    position1 = block_sum(position1, shared);
    position_sqr1 = block_sum(position_sqr1, shared);
    norm2 = block_sum(norm2, shared);
    trap2 = block_sum(trap2, shared);
    interaction_potential2 = block_sum(interaction_potential2, shared);
    position2 = block_sum(position2, shared);
    position_sqr2 = block_sum(position_sqr2, shared);
    interaction_energy = block_sum(interaction_energy, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = norm1;
        partials[gridDim.x + blockIdx.x] = trap1;
        partials[2 * gridDim.x + blockIdx.x] = interaction_potential1;
        partials[3 * gridDim.x + blockIdx.x] = position1;
        partials[4 * gridDim.x + blockIdx.x] = position_sqr1;
        partials[5 * gridDim.x + blockIdx.x] = norm2;
        partials[6 * gridDim.x + blockIdx.x] = trap2;
        partials[7 * gridDim.x + blockIdx.x] = interaction_potential2;
        partials[8 * gridDim.x + blockIdx.x] = position2;
        partials[9 * gridDim.x + blockIdx.x] = position_sqr2;
        partials[10 * gridDim.x + blockIdx.x] = interaction_energy;
    }
}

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
        double2 value = psi_p[i];
        double density = value.x * value.x + value.y * value.y;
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
