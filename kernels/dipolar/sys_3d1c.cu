#define CUTOFF_EXPANSION_THRESHOLD __THRESHOLD_VALUE__

extern "C" __global__ void density_into_complex(
    double2* phi,
    const double2* psi
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double re = psi[idx].x;
    double im = psi[idx].y;
    phi[idx] = make_double2(re * re + im * im, 0.0);
}

extern "C" __global__ void apply_dipolar_kernel(
    double2* phi,
    const double* kx,
    const double* ky,
    const double* kz,
    double strength,
    double ex,
    double ey,
    double ez,
    double cutoff_radius,
    double grid_size_inv,
    unsigned int size_y_pow,
    unsigned int size_z_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> (size_y_pow + size_z_pow);
    unsigned int idx_y = (idx >> size_z_pow) & ((1u << size_y_pow) - 1u);
    unsigned int idx_z = idx & ((1u << size_z_pow) - 1u);

    double k_x = kx[idx_x];
    double k_y = ky[idx_y];
    double k_z = kz[idx_z];
    double k_sqr = k_x * k_x + k_y * k_y + k_z * k_z;
    if (k_sqr == 0.0) {
        phi[idx] = make_double2(0.0, 0.0);
        return;
    }

    double xi = cutoff_radius * sqrt(k_sqr);
    double xi_sqr = xi * xi;
    double cutoff;
    if (xi < CUTOFF_EXPANSION_THRESHOLD) {
        cutoff = xi_sqr * (0.1 + xi_sqr * (-1.0 / 280.0 + xi_sqr / 15120.0));
    } else {
        double sin_xi, cos_xi;
        sincos(xi, &sin_xi, &cos_xi);
        cutoff = 1.0 + 3.0 * (cos_xi - sin_xi / xi) / xi_sqr;
    }

    double projection = ex * k_x + ey * k_y + ez * k_z;
    double factor = strength * cutoff
        * (3.0 * projection * projection / k_sqr - 1.0) * grid_size_inv;
    phi[idx].x *= factor;
    phi[idx].y *= factor;
}

extern "C" __global__ void dipolar_energy(
    const double2* psi,
    const double2* phi,
    double* partials,
    unsigned int grid_size
) {
    extern __shared__ double shared[];

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    double energy = 0.0;
    for (unsigned int i = idx; i < grid_size; i += blockDim.x * gridDim.x) {
        double density = psi[i].x * psi[i].x + psi[i].y * psi[i].y;
        energy += 0.5 * density * phi[i].x;
    }

    energy = block_sum(energy, shared);
    if (threadIdx.x == 0) {
        partials[blockIdx.x] = energy;
    }
}
