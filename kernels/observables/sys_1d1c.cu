__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

__INTERACTION_ENERGY_DENSITY__

extern "C" __global__ void position_quantities(
    const double2* psi,
    const double* x,
    double* partials,
    unsigned int grid_size,
    double time
) {
    extern __shared__ double shared[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double norm = 0.0;
    double trap = 0.0;
    double interaction_energy = 0.0;
    double interaction_potential = 0.0;
    double position = 0.0;
    double position_sqr = 0.0;
    for (unsigned int i = idx; i < grid_size; i += blockDim.x * gridDim.x) {
        double2 value = psi[i];
        double density = value.x * value.x + value.y * value.y;
        norm += density;
        trap += v_ext(x[i], time) * density;
        interaction_energy += e_int(density, time);
        interaction_potential += v_int(density, time) * density;
        position += x[i] * density;
        position_sqr += x[i] * x[i] * density;
    }

    norm = block_sum(norm, shared);
    trap = block_sum(trap, shared);
    interaction_energy = block_sum(interaction_energy, shared);
    interaction_potential = block_sum(interaction_potential, shared);
    position = block_sum(position, shared);
    position_sqr = block_sum(position_sqr, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = norm;
        partials[gridDim.x + blockIdx.x] = trap;
        partials[2 * gridDim.x + blockIdx.x] = interaction_energy;
        partials[3 * gridDim.x + blockIdx.x] = interaction_potential;
        partials[4 * gridDim.x + blockIdx.x] = position;
        partials[5 * gridDim.x + blockIdx.x] = position_sqr;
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
