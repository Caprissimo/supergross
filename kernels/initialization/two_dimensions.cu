__INITIALIZATION__

__device__ double2 into_complex(double value) {
    return make_double2(value, 0.0);
}

__device__ double2 into_complex(double2 value) {
    return value;
}

extern "C" __global__ void initialize_psi(
    double2* psi,
    const double* x,
    const double* y,
    unsigned int size_y_pow
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int idx_x = idx >> size_y_pow;
    unsigned int idx_y = idx & ((1u << size_y_pow) - 1u);

    psi[idx] = into_complex(init(x[idx_x], y[idx_y]));
}
