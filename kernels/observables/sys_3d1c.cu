__TRAP_POTENTIAL__

__INTERACTION_POTENTIAL__

__INTERACTION_ENERGY_DENSITY__

extern "C" __global__ void position_quantities(
    const double2* psi,
    const double* x,
    const double* y,
    const double* z,
    double* partials,
    unsigned int grid_size,
    unsigned int size_y_pow,
    unsigned int size_z_pow,
    double time
) {
    extern __shared__ double shared[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double norm = 0.0;
    double trap = 0.0;
    double interaction_energy = 0.0;
    double interaction_potential = 0.0;
    double position_x = 0.0;
    double position_y = 0.0;
    double position_z = 0.0;
    double position_x_sqr = 0.0;
    double position_y_sqr = 0.0;
    double position_z_sqr = 0.0;
    for (unsigned int i = idx; i < grid_size; i += blockDim.x * gridDim.x) {
        unsigned int idx_x = i >> (size_y_pow + size_z_pow);
        unsigned int idx_y = (i >> size_z_pow) & ((1u << size_y_pow) - 1u);
        unsigned int idx_z = i & ((1u << size_z_pow) - 1u);

        double2 value = psi[i];
        double density = value.x * value.x + value.y * value.y;
        norm += density;
        trap += v_ext(x[idx_x], y[idx_y], z[idx_z], time) * density;
        interaction_energy += e_int(density, time);
        interaction_potential += v_int(density, time) * density;
        position_x += x[idx_x] * density;
        position_y += y[idx_y] * density;
        position_z += z[idx_z] * density;
        position_x_sqr += x[idx_x] * x[idx_x] * density;
        position_y_sqr += y[idx_y] * y[idx_y] * density;
        position_z_sqr += z[idx_z] * z[idx_z] * density;
    }

    norm = block_sum(norm, shared);
    trap = block_sum(trap, shared);
    interaction_energy = block_sum(interaction_energy, shared);
    interaction_potential = block_sum(interaction_potential, shared);
    position_x = block_sum(position_x, shared);
    position_y = block_sum(position_y, shared);
    position_z = block_sum(position_z, shared);
    position_x_sqr = block_sum(position_x_sqr, shared);
    position_y_sqr = block_sum(position_y_sqr, shared);
    position_z_sqr = block_sum(position_z_sqr, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = norm;
        partials[gridDim.x + blockIdx.x] = trap;
        partials[2 * gridDim.x + blockIdx.x] = interaction_energy;
        partials[3 * gridDim.x + blockIdx.x] = interaction_potential;
        partials[4 * gridDim.x + blockIdx.x] = position_x;
        partials[5 * gridDim.x + blockIdx.x] = position_y;
        partials[6 * gridDim.x + blockIdx.x] = position_z;
        partials[7 * gridDim.x + blockIdx.x] = position_x_sqr;
        partials[8 * gridDim.x + blockIdx.x] = position_y_sqr;
        partials[9 * gridDim.x + blockIdx.x] = position_z_sqr;
    }
}

extern "C" __global__ void momentum_quantities(
    const double2* psi_p,
    const double* px,
    const double* py,
    const double* pz,
    double* partials,
    unsigned int grid_size,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    extern __shared__ double shared[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double norm = 0.0;
    double momentum_x = 0.0;
    double momentum_y = 0.0;
    double momentum_z = 0.0;
    double momentum_x_sqr = 0.0;
    double momentum_y_sqr = 0.0;
    double momentum_z_sqr = 0.0;
    for (unsigned int i = idx; i < grid_size; i += blockDim.x * gridDim.x) {
        unsigned int idx_x = i >> (size_y_pow + size_z_pow);
        unsigned int idx_y = (i >> size_z_pow) & ((1u << size_y_pow) - 1u);
        unsigned int idx_z = i & ((1u << size_z_pow) - 1u);
        double2 value = psi_p[i];
        double density = value.x * value.x + value.y * value.y;
        norm += density;
        momentum_x += px[idx_x] * density;
        momentum_y += py[idx_y] * density;
        momentum_z += pz[idx_z] * density;
        momentum_x_sqr += px[idx_x] * px[idx_x] * density;
        momentum_y_sqr += py[idx_y] * py[idx_y] * density;
        momentum_z_sqr += pz[idx_z] * pz[idx_z] * density;
    }

    norm = block_sum(norm, shared);
    momentum_x = block_sum(momentum_x, shared);
    momentum_y = block_sum(momentum_y, shared);
    momentum_z = block_sum(momentum_z, shared);
    momentum_x_sqr = block_sum(momentum_x_sqr, shared);
    momentum_y_sqr = block_sum(momentum_y_sqr, shared);
    momentum_z_sqr = block_sum(momentum_z_sqr, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = norm;
        partials[gridDim.x + blockIdx.x] = momentum_x;
        partials[2 * gridDim.x + blockIdx.x] = momentum_y;
        partials[3 * gridDim.x + blockIdx.x] = momentum_z;
        partials[4 * gridDim.x + blockIdx.x] = momentum_x_sqr;
        partials[5 * gridDim.x + blockIdx.x] = momentum_y_sqr;
        partials[6 * gridDim.x + blockIdx.x] = momentum_z_sqr;
    }
}
