extern "C" __global__ void transpose_yz(
    const double2* input, double2* output, unsigned int rows, unsigned int cols
) {
    __shared__ double2 tile[TILE_SIZE][TILE_SIZE + 1];

    unsigned int tiles_x = (cols + TILE_SIZE - 1) / TILE_SIZE;
    unsigned int tiles_y = (rows + TILE_SIZE - 1) / TILE_SIZE;
    unsigned int tile_x = blockIdx.x % tiles_x;
    unsigned int tile_y = (blockIdx.x / tiles_x) % tiles_y;
    unsigned int base = (blockIdx.x / (tiles_x * tiles_y)) * rows * cols;

    unsigned int col = tile_x * TILE_SIZE + threadIdx.x;
    unsigned int row = tile_y * TILE_SIZE + threadIdx.y;
    for (unsigned int j = 0; j < TILE_SIZE; j += blockDim.y) {
        if (col < cols && row + j < rows) {
            tile[threadIdx.y + j][threadIdx.x] = input[base + (row + j) * cols + col];
        }
    }
    __syncthreads();

    col = tile_y * TILE_SIZE + threadIdx.x;
    row = tile_x * TILE_SIZE + threadIdx.y;
    for (unsigned int j = 0; j < TILE_SIZE; j += blockDim.y) {
        if (col < rows && row + j < cols) {
            output[base + (row + j) * rows + col] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}
