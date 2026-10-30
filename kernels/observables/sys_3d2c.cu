__TRAP_POTENTIAL_1__

__TRAP_POTENTIAL_2__

__INTERACTION_POTENTIAL_1__

__INTERACTION_POTENTIAL_2__

__INTERACTION_ENERGY_DENSITY__

extern "C" __global__ void position_quantities(
    const double2* psi1,
    const double2* psi2,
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

    double norm1 = 0.0;
    double trap1 = 0.0;
    double interaction_potential1 = 0.0;
    double position_x1 = 0.0;
    double position_y1 = 0.0;
    double position_z1 = 0.0;
    double position_x_sqr1 = 0.0;
    double position_y_sqr1 = 0.0;
    double position_z_sqr1 = 0.0;
    double norm2 = 0.0;
    double trap2 = 0.0;
    double interaction_potential2 = 0.0;
    double position_x2 = 0.0;
    double position_y2 = 0.0;
    double position_z2 = 0.0;
    double position_x_sqr2 = 0.0;
    double position_y_sqr2 = 0.0;
    double position_z_sqr2 = 0.0;
    double interaction_energy = 0.0;
    for (unsigned int i = idx; i < grid_size; i += blockDim.x * gridDim.x) {
        unsigned int idx_x = i >> (size_y_pow + size_z_pow);
        unsigned int idx_y = (i >> size_z_pow) & ((1u << size_y_pow) - 1u);
        unsigned int idx_z = i & ((1u << size_z_pow) - 1u);

        double density1 = psi1[i].x * psi1[i].x + psi1[i].y * psi1[i].y;
        double density2 = psi2[i].x * psi2[i].x + psi2[i].y * psi2[i].y;
        norm1 += density1;
        trap1 += v_ext1(x[idx_x], y[idx_y], z[idx_z], time) * density1;
        interaction_potential1 += v_int1(density1, density2, time) * density1;
        position_x1 += x[idx_x] * density1;
        position_y1 += y[idx_y] * density1;
        position_z1 += z[idx_z] * density1;
        position_x_sqr1 += x[idx_x] * x[idx_x] * density1;
        position_y_sqr1 += y[idx_y] * y[idx_y] * density1;
        position_z_sqr1 += z[idx_z] * z[idx_z] * density1;
        norm2 += density2;
        trap2 += v_ext2(x[idx_x], y[idx_y], z[idx_z], time) * density2;
        interaction_potential2 += v_int2(density1, density2, time) * density2;
        position_x2 += x[idx_x] * density2;
        position_y2 += y[idx_y] * density2;
        position_z2 += z[idx_z] * density2;
        position_x_sqr2 += x[idx_x] * x[idx_x] * density2;
        position_y_sqr2 += y[idx_y] * y[idx_y] * density2;
        position_z_sqr2 += z[idx_z] * z[idx_z] * density2;
        interaction_energy += e_int(density1, density2, time);
    }

    norm1 = block_sum(norm1, shared);
    trap1 = block_sum(trap1, shared);
    interaction_potential1 = block_sum(interaction_potential1, shared);
    position_x1 = block_sum(position_x1, shared);
    position_y1 = block_sum(position_y1, shared);
    position_z1 = block_sum(position_z1, shared);
    position_x_sqr1 = block_sum(position_x_sqr1, shared);
    position_y_sqr1 = block_sum(position_y_sqr1, shared);
    position_z_sqr1 = block_sum(position_z_sqr1, shared);
    norm2 = block_sum(norm2, shared);
    trap2 = block_sum(trap2, shared);
    interaction_potential2 = block_sum(interaction_potential2, shared);
    position_x2 = block_sum(position_x2, shared);
    position_y2 = block_sum(position_y2, shared);
    position_z2 = block_sum(position_z2, shared);
    position_x_sqr2 = block_sum(position_x_sqr2, shared);
    position_y_sqr2 = block_sum(position_y_sqr2, shared);
    position_z_sqr2 = block_sum(position_z_sqr2, shared);
    interaction_energy = block_sum(interaction_energy, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = norm1;
        partials[gridDim.x + blockIdx.x] = trap1;
        partials[2 * gridDim.x + blockIdx.x] = interaction_potential1;
        partials[3 * gridDim.x + blockIdx.x] = position_x1;
        partials[4 * gridDim.x + blockIdx.x] = position_y1;
        partials[5 * gridDim.x + blockIdx.x] = position_z1;
        partials[6 * gridDim.x + blockIdx.x] = position_x_sqr1;
        partials[7 * gridDim.x + blockIdx.x] = position_y_sqr1;
        partials[8 * gridDim.x + blockIdx.x] = position_z_sqr1;
        partials[9 * gridDim.x + blockIdx.x] = norm2;
        partials[10 * gridDim.x + blockIdx.x] = trap2;
        partials[11 * gridDim.x + blockIdx.x] = interaction_potential2;
        partials[12 * gridDim.x + blockIdx.x] = position_x2;
        partials[13 * gridDim.x + blockIdx.x] = position_y2;
        partials[14 * gridDim.x + blockIdx.x] = position_z2;
        partials[15 * gridDim.x + blockIdx.x] = position_x_sqr2;
        partials[16 * gridDim.x + blockIdx.x] = position_y_sqr2;
        partials[17 * gridDim.x + blockIdx.x] = position_z_sqr2;
        partials[18 * gridDim.x + blockIdx.x] = interaction_energy;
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
        double density = psi_p[i].x * psi_p[i].x + psi_p[i].y * psi_p[i].y;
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
