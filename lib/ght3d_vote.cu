/**
 * 3D Generalized Hough Transform - CUDA voting kernels.
 *
 * Compiled with: nvcc -shared -Xcompiler -fPIC -o ght3d_vote.so ght3d_vote.cu
 * Called via ctypes from Python.
 */

#include <math.h>
#include <stdio.h>

extern "C" {

/**
 * Coarse voting kernel.
 * Each thread handles one test triangle, iterates matching R-table bins,
 * and casts votes via atomicAdd.
 */
__global__ void coarse_vote_kernel(
    const double* __restrict__ test_centroids,  // (n_test, 3)
    const double* __restrict__ test_normals,    // (n_test, 3)
    const double* __restrict__ ref_normals,     // (n_ref, 3)
    const double* __restrict__ to_cog_dirs,     // (n_ref, 3)
    const double* __restrict__ distances,       // (n_ref,)
    const int*    __restrict__ bin_starts,       // (n_bins,)
    const int*    __restrict__ bin_counts,       // (n_bins,)
    int n_test, int n_phi, int n_theta,
    double scale,
    double origin_x, double origin_y, double origin_z,
    double voxel_size,
    int acc_x, int acc_y, int acc_z,
    int* accumulator)                           // (acc_x, acc_y, acc_z)
{
    int ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= n_test) return;

    double tnx = test_normals[ti * 3 + 0];
    double tny = test_normals[ti * 3 + 1];
    double tnz = test_normals[ti * 3 + 2];
    double tcx = test_centroids[ti * 3 + 0];
    double tcy = test_centroids[ti * 3 + 1];
    double tcz = test_centroids[ti * 3 + 2];

    // Discretize test normal
    double clamped = fmin(fmax(tnz, -1.0), 1.0);
    double theta = acos(clamped);
    double phi = atan2(tny, tnx);
    if (phi < 0.0) phi += 2.0 * M_PI;

    int phi_bin = ((int)(phi / (2.0 * M_PI) * n_phi)) % n_phi;
    int theta_bin = (int)(theta / M_PI * n_theta);
    if (theta_bin >= n_theta) theta_bin = n_theta - 1;

    // Iterate over this bin + 8 neighbors
    for (int dp = -1; dp <= 1; dp++) {
        for (int dt = -1; dt <= 1; dt++) {
            int p = (phi_bin + dp + n_phi) % n_phi;
            int t = theta_bin + dt;
            if (t < 0 || t >= n_theta) continue;

            int flat_bin = p * n_theta + t;
            int start = bin_starts[flat_bin];
            int count = bin_counts[flat_bin];

            for (int ri = start; ri < start + count; ri++) {
                double rnx = ref_normals[ri * 3 + 0];
                double rny = ref_normals[ri * 3 + 1];
                double rnz = ref_normals[ri * 3 + 2];

                // Cross product test_normal x ref_normal
                double vx = tny * rnz - tnz * rny;
                double vy = tnz * rnx - tnx * rnz;
                double vz = tnx * rny - tny * rnx;

                double c = tnx * rnx + tny * rny + tnz * rnz;
                double s = sqrt(vx * vx + vy * vy + vz * vz);

                double dx = to_cog_dirs[ri * 3 + 0];
                double dy = to_cog_dirs[ri * 3 + 1];
                double dz = to_cog_dirs[ri * 3 + 2];

                if (s < 1e-10) {
                    if (c < 0) { dx = -dx; dy = -dy; dz = -dz; }
                } else {
                    double kx = vx / s, ky = vy / s, kz = vz / s;
                    double cx_ = ky * dz - kz * dy;
                    double cy_ = kz * dx - kx * dz;
                    double cz_ = kx * dy - ky * dx;
                    double kdv = kx * dx + ky * dy + kz * dz;
                    double omc = 1.0 - c;
                    double rx = dx * c + cx_ * s + kx * kdv * omc;
                    double ry = dy * c + cy_ * s + ky * kdv * omc;
                    double rz = dz * c + cz_ * s + kz * kdv * omc;
                    dx = rx; dy = ry; dz = rz;
                }

                double dist = distances[ri] * scale;
                double est_x = tcx + dx * dist;
                double est_y = tcy + dy * dist;
                double est_z = tcz + dz * dist;

                int ix = (int)((est_x - origin_x) / voxel_size);
                int iy = (int)((est_y - origin_y) / voxel_size);
                int iz = (int)((est_z - origin_z) / voxel_size);

                if (ix >= 0 && ix < acc_x && iy >= 0 && iy < acc_y && iz >= 0 && iz < acc_z) {
                    atomicAdd(&accumulator[ix * acc_y * acc_z + iy * acc_z + iz], 1);
                }
            }
        }
    }
}


/**
 * Fine voting kernel with distance variance.
 */
__global__ void fine_vote_kernel(
    const double* __restrict__ test_centroids,
    const double* __restrict__ test_normals,
    const double* __restrict__ ref_normals,
    const double* __restrict__ to_cog_dirs,
    const double* __restrict__ distances,
    const int*    __restrict__ bin_starts,
    const int*    __restrict__ bin_counts,
    int n_test, int n_phi, int n_theta,
    double scale,
    double fine_origin_x, double fine_origin_y, double fine_origin_z,
    double fine_voxel_size, int fine_shape,
    int dist_var_steps, double dist_var_range,
    int* accumulator)
{
    int ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= n_test) return;

    double tnx = test_normals[ti * 3 + 0];
    double tny = test_normals[ti * 3 + 1];
    double tnz = test_normals[ti * 3 + 2];
    double tcx = test_centroids[ti * 3 + 0];
    double tcy = test_centroids[ti * 3 + 1];
    double tcz = test_centroids[ti * 3 + 2];

    double clamped = fmin(fmax(tnz, -1.0), 1.0);
    double theta = acos(clamped);
    double phi = atan2(tny, tnx);
    if (phi < 0.0) phi += 2.0 * M_PI;

    int phi_bin = ((int)(phi / (2.0 * M_PI) * n_phi)) % n_phi;
    int theta_bin = (int)(theta / M_PI * n_theta);
    if (theta_bin >= n_theta) theta_bin = n_theta - 1;

    int dv_denom = (dist_var_steps > 1) ? (dist_var_steps - 1) : 1;

    for (int dp = -1; dp <= 1; dp++) {
        for (int dt = -1; dt <= 1; dt++) {
            int p = (phi_bin + dp + n_phi) % n_phi;
            int t = theta_bin + dt;
            if (t < 0 || t >= n_theta) continue;

            int flat_bin = p * n_theta + t;
            int start = bin_starts[flat_bin];
            int count = bin_counts[flat_bin];

            for (int ri = start; ri < start + count; ri++) {
                double rnx = ref_normals[ri * 3 + 0];
                double rny = ref_normals[ri * 3 + 1];
                double rnz = ref_normals[ri * 3 + 2];

                double vx = tny * rnz - tnz * rny;
                double vy = tnz * rnx - tnx * rnz;
                double vz = tnx * rny - tny * rnx;

                double c = tnx * rnx + tny * rny + tnz * rnz;
                double s = sqrt(vx * vx + vy * vy + vz * vz);

                double dx = to_cog_dirs[ri * 3 + 0];
                double dy = to_cog_dirs[ri * 3 + 1];
                double dz = to_cog_dirs[ri * 3 + 2];

                if (s < 1e-10) {
                    if (c < 0) { dx = -dx; dy = -dy; dz = -dz; }
                } else {
                    double kx = vx / s, ky = vy / s, kz = vz / s;
                    double cx_ = ky * dz - kz * dy;
                    double cy_ = kz * dx - kx * dz;
                    double cz_ = kx * dy - ky * dx;
                    double kdv = kx * dx + ky * dy + kz * dz;
                    double omc = 1.0 - c;
                    double rx = dx * c + cx_ * s + kx * kdv * omc;
                    double ry = dy * c + cy_ * s + ky * kdv * omc;
                    double rz = dz * c + cz_ * s + kz * kdv * omc;
                    dx = rx; dy = ry; dz = rz;
                }

                double base_dist = distances[ri] * scale;

                for (int dv = 0; dv < dist_var_steps; dv++) {
                    double factor = 1.0 + dist_var_range * (2.0 * dv / dv_denom - 1.0);
                    double d = base_dist * factor;

                    double est_x = tcx + dx * d;
                    double est_y = tcy + dy * d;
                    double est_z = tcz + dz * d;

                    int ix = (int)((est_x - fine_origin_x) / fine_voxel_size);
                    int iy = (int)((est_y - fine_origin_y) / fine_voxel_size);
                    int iz = (int)((est_z - fine_origin_z) / fine_voxel_size);

                    if (ix >= 0 && ix < fine_shape && iy >= 0 && iy < fine_shape && iz >= 0 && iz < fine_shape) {
                        atomicAdd(&accumulator[ix * fine_shape * fine_shape + iy * fine_shape + iz], 1);
                    }
                }
            }
        }
    }
}


/**
 * Host-callable wrapper that manages memory and launches the coarse kernel.
 * Operates on host pointers - handles all GPU allocation/transfer internally.
 */
int launch_coarse_vote(
    const double* h_test_centroids, const double* h_test_normals, int n_test,
    const double* h_ref_normals, const double* h_to_cog_dirs,
    const double* h_distances, int n_ref,
    const int* h_bin_starts, const int* h_bin_counts, int n_bins,
    int n_phi, int n_theta,
    double scale,
    double origin_x, double origin_y, double origin_z,
    double voxel_size,
    int acc_x, int acc_y, int acc_z,
    int* h_accumulator)
{
    double *d_tc, *d_tn, *d_rn, *d_td, *d_dist;
    int *d_bs, *d_bc, *d_acc;

    size_t sz_test3 = n_test * 3 * sizeof(double);
    size_t sz_ref3  = n_ref * 3 * sizeof(double);
    size_t sz_ref   = n_ref * sizeof(double);
    size_t sz_bins  = n_bins * sizeof(int);
    size_t sz_acc   = (size_t)acc_x * acc_y * acc_z * sizeof(int);

    cudaMalloc(&d_tc, sz_test3);
    cudaMalloc(&d_tn, sz_test3);
    cudaMalloc(&d_rn, sz_ref3);
    cudaMalloc(&d_td, sz_ref3);
    cudaMalloc(&d_dist, sz_ref);
    cudaMalloc(&d_bs, sz_bins);
    cudaMalloc(&d_bc, sz_bins);
    cudaMalloc(&d_acc, sz_acc);

    cudaMemcpy(d_tc, h_test_centroids, sz_test3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tn, h_test_normals, sz_test3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rn, h_ref_normals, sz_ref3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_td, h_to_cog_dirs, sz_ref3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dist, h_distances, sz_ref, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bs, h_bin_starts, sz_bins, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bc, h_bin_counts, sz_bins, cudaMemcpyHostToDevice);
    cudaMemset(d_acc, 0, sz_acc);

    int threads = 256;
    int blocks = (n_test + threads - 1) / threads;

    coarse_vote_kernel<<<blocks, threads>>>(
        d_tc, d_tn, d_rn, d_td, d_dist, d_bs, d_bc,
        n_test, n_phi, n_theta, scale,
        origin_x, origin_y, origin_z, voxel_size,
        acc_x, acc_y, acc_z, d_acc
    );

    cudaDeviceSynchronize();
    cudaMemcpy(h_accumulator, d_acc, sz_acc, cudaMemcpyDeviceToHost);

    cudaFree(d_tc); cudaFree(d_tn); cudaFree(d_rn);
    cudaFree(d_td); cudaFree(d_dist);
    cudaFree(d_bs); cudaFree(d_bc); cudaFree(d_acc);

    return 0;
}


/**
 * Host-callable wrapper for fine voting kernel.
 */
int launch_fine_vote(
    const double* h_test_centroids, const double* h_test_normals, int n_test,
    const double* h_ref_normals, const double* h_to_cog_dirs,
    const double* h_distances, int n_ref,
    const int* h_bin_starts, const int* h_bin_counts, int n_bins,
    int n_phi, int n_theta,
    double scale,
    double fine_origin_x, double fine_origin_y, double fine_origin_z,
    double fine_voxel_size, int fine_shape,
    int dist_var_steps, double dist_var_range,
    int* h_accumulator)
{
    double *d_tc, *d_tn, *d_rn, *d_td, *d_dist;
    int *d_bs, *d_bc, *d_acc;

    size_t sz_test3 = n_test * 3 * sizeof(double);
    size_t sz_ref3  = n_ref * 3 * sizeof(double);
    size_t sz_ref   = n_ref * sizeof(double);
    size_t sz_bins  = n_bins * sizeof(int);
    size_t sz_acc   = (size_t)fine_shape * fine_shape * fine_shape * sizeof(int);

    cudaMalloc(&d_tc, sz_test3);
    cudaMalloc(&d_tn, sz_test3);
    cudaMalloc(&d_rn, sz_ref3);
    cudaMalloc(&d_td, sz_ref3);
    cudaMalloc(&d_dist, sz_ref);
    cudaMalloc(&d_bs, sz_bins);
    cudaMalloc(&d_bc, sz_bins);
    cudaMalloc(&d_acc, sz_acc);

    cudaMemcpy(d_tc, h_test_centroids, sz_test3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tn, h_test_normals, sz_test3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rn, h_ref_normals, sz_ref3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_td, h_to_cog_dirs, sz_ref3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dist, h_distances, sz_ref, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bs, h_bin_starts, sz_bins, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bc, h_bin_counts, sz_bins, cudaMemcpyHostToDevice);
    cudaMemset(d_acc, 0, sz_acc);

    int threads = 256;
    int blocks = (n_test + threads - 1) / threads;

    fine_vote_kernel<<<blocks, threads>>>(
        d_tc, d_tn, d_rn, d_td, d_dist, d_bs, d_bc,
        n_test, n_phi, n_theta, scale,
        fine_origin_x, fine_origin_y, fine_origin_z,
        fine_voxel_size, fine_shape,
        dist_var_steps, dist_var_range, d_acc
    );

    cudaDeviceSynchronize();
    cudaMemcpy(h_accumulator, d_acc, sz_acc, cudaMemcpyDeviceToHost);

    cudaFree(d_tc); cudaFree(d_tn); cudaFree(d_rn);
    cudaFree(d_td); cudaFree(d_dist);
    cudaFree(d_bs); cudaFree(d_bc); cudaFree(d_acc);

    return 0;
}

/**
 * Batch coarse voting for multiple scales. Allocates GPU memory once,
 * runs kernel for each scale, copies results back.
 * h_accumulators is a flat array of n_scales * acc_x * acc_y * acc_z ints.
 */
int launch_coarse_vote_batch(
    const double* h_test_centroids, const double* h_test_normals, int n_test,
    const double* h_ref_normals, const double* h_to_cog_dirs,
    const double* h_distances, int n_ref,
    const int* h_bin_starts, const int* h_bin_counts, int n_bins,
    int n_phi, int n_theta,
    const double* h_scales, int n_scales,
    double origin_x, double origin_y, double origin_z,
    double voxel_size,
    int acc_x, int acc_y, int acc_z,
    int* h_accumulators)
{
    double *d_tc, *d_tn, *d_rn, *d_td, *d_dist;
    int *d_bs, *d_bc, *d_acc;

    size_t sz_test3 = n_test * 3 * sizeof(double);
    size_t sz_ref3  = n_ref * 3 * sizeof(double);
    size_t sz_ref   = n_ref * sizeof(double);
    size_t sz_bins  = n_bins * sizeof(int);
    size_t sz_acc   = (size_t)acc_x * acc_y * acc_z * sizeof(int);

    // Allocate once
    cudaMalloc(&d_tc, sz_test3);
    cudaMalloc(&d_tn, sz_test3);
    cudaMalloc(&d_rn, sz_ref3);
    cudaMalloc(&d_td, sz_ref3);
    cudaMalloc(&d_dist, sz_ref);
    cudaMalloc(&d_bs, sz_bins);
    cudaMalloc(&d_bc, sz_bins);
    cudaMalloc(&d_acc, sz_acc);

    // Transfer once
    cudaMemcpy(d_tc, h_test_centroids, sz_test3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tn, h_test_normals, sz_test3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rn, h_ref_normals, sz_ref3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_td, h_to_cog_dirs, sz_ref3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dist, h_distances, sz_ref, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bs, h_bin_starts, sz_bins, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bc, h_bin_counts, sz_bins, cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (n_test + threads - 1) / threads;

    // Run kernel for each scale
    for (int si = 0; si < n_scales; si++) {
        cudaMemset(d_acc, 0, sz_acc);

        coarse_vote_kernel<<<blocks, threads>>>(
            d_tc, d_tn, d_rn, d_td, d_dist, d_bs, d_bc,
            n_test, n_phi, n_theta, h_scales[si],
            origin_x, origin_y, origin_z, voxel_size,
            acc_x, acc_y, acc_z, d_acc
        );

        cudaDeviceSynchronize();
        cudaMemcpy(h_accumulators + (size_t)si * acc_x * acc_y * acc_z,
                   d_acc, sz_acc, cudaMemcpyDeviceToHost);
    }

    cudaFree(d_tc); cudaFree(d_tn); cudaFree(d_rn);
    cudaFree(d_td); cudaFree(d_dist);
    cudaFree(d_bs); cudaFree(d_bc); cudaFree(d_acc);

    return 0;
}

} // extern "C"
