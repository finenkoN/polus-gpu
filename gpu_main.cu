#include <cuda_runtime.h>
#include <mpi.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double elapsed_seconds(const Clock::time_point& start, const Clock::time_point& end) {
    return std::chrono::duration<double>(end - start).count();
}

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << ": "         \
                      << cudaGetErrorString(err__) << std::endl;                         \
            MPI_Abort(MPI_COMM_WORLD, 10);                                               \
        }                                                                                \
    } while (0)

struct ProcessGrid {
    int px;
    int py;
};

struct GridPoint {
    int i;
    int j;
    double value;
};

__host__ __device__ static double phi(double x, double y) {
    return sin(x + y);
}

__device__ static double circle_primitive_dev(double x) {
    if (x < -1.0) x = -1.0;
    if (x > 1.0) x = 1.0;
    double inside = 1.0 - x * x;
    if (inside < 0.0) inside = 0.0;
    return 0.5 * (x * sqrt(inside) + asin(x));
}

__device__ static double x_limit_dev(double y) {
    if (y <= 1.0) return 0.0;
    if (y >= 2.0) return 1.0;
    double d = 2.0 - y;
    double inside = 1.0 - d * d;
    return sqrt(inside > 0.0 ? inside : 0.0);
}

__device__ static double transition_area_dev(double yr, double a, double b) {
    if (b <= a) return 0.0;
    return (yr - 2.0) * (b - a) + circle_primitive_dev(b) - circle_primitive_dev(a);
}

__device__ static double fictitious_area_dev(double xl, double xr, double yl, double yr) {
    if (yr <= 1.0 || xl >= 1.0 || xr <= -1.0) return 0.0;

    const double hy = yr - yl;
    const double tl = x_limit_dev(yl);
    const double tr = x_limit_dev(yr);

    double left = xl > -tl ? xl : -tl;
    double right = xr < tl ? xr : tl;
    double diff = right - left;
    double area = (diff > 0.0 ? diff : 0.0) * hy;

    left = xl > tl ? xl : tl;
    right = xr < tr ? xr : tr;
    area += transition_area_dev(yr, left, right);

    left = xl > -tr ? xl : -tr;
    right = xr < -tl ? xr : -tl;
    area += transition_area_dev(yr, left, right);

    const double cell_area = (xr - xl) * hy;
    if (area < 0.0) area = 0.0;
    if (area > cell_area) area = cell_area;
    return area;
}

static int block_size(int total, int parts, int coord) {
    const int base = total / parts;
    const int rem = total % parts;
    return base + (coord < rem ? 1 : 0);
}

static int block_start(int total, int parts, int coord) {
    const int base = total / parts;
    const int rem = total % parts;
    return coord * base + std::min(coord, rem);
}

static ProcessGrid choose_process_grid(int nx, int ny, int processes) {
    ProcessGrid best{0, 0};
    double best_score = 1.0e100;

    for (int px = 1; px <= processes; ++px) {
        if (processes % px != 0) continue;
        const int py = processes / px;
        if (px > nx || py > ny) continue;

        bool valid = true;
        double score = 0.0;
        for (int cy = 0; cy < py && valid; ++cy) {
            const int local_ny = block_size(ny, py, cy);
            for (int cx = 0; cx < px; ++cx) {
                const int local_nx = block_size(nx, px, cx);
                const double ratio = static_cast<double>(local_nx) / local_ny;
                if (ratio < 0.5 - 1.0e-12 || ratio > 2.0 + 1.0e-12) {
                    valid = false;
                    break;
                }
                score = std::max(score, std::fabs(std::log(ratio)));
            }
        }
        if (valid && score < best_score) {
            best_score = score;
            best = {px, py};
        }
    }
    return best;
}

// ==================== CUDA ÊÅÐÍÅËÛ ====================

__global__ void build_system_kernel(
    int M, int N, int local_nx, int local_ny, int first_i, int first_j,
    std::size_t stride, double hx, double hy, double cell_area, double q_fictitious,
    double* rhs, double* diag) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > local_nx || j > local_ny) return;

    const double hx2 = hx * hx;
    const double hy2 = hy * hy;
    const int gi = first_i + i - 1;
    const int gj = first_j + j - 1;
    const double x = -2.0 + gi * hx;
    const double y = -2.0 + gj * hy;
    const double xl = x - 0.5 * hx;
    const double xr = x + 0.5 * hx;
    const double yl = y - 0.5 * hy;
    const double yr = y + 0.5 * hy;

    const double area_fict = fictitious_area_dev(xl, xr, yl, yr);
    const double fict_fraction = area_fict / cell_area;
    const double domain_fraction = 1.0 - fict_fraction;
    const double q = fict_fraction * q_fictitious;
    double rhs_val = domain_fraction + q * phi(x, y);

    if (gi == 1) rhs_val += phi(-2.0, y) / hx2;
    if (gi == M - 1) rhs_val += phi(-2.0 + M * hx, y) / hx2;
    if (gj == 1) rhs_val += phi(x, -2.0) / hy2;
    if (gj == N - 1) rhs_val += phi(x, -2.0 + N * hy) / hy2;

    const std::size_t k = static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(i);
    rhs[k] = rhs_val;
    diag[k] = 2.0 / hx2 + 2.0 / hy2 + q;
}

__global__ void pack_x_kernel(const double* v, double* buf, int col, int local_ny, std::size_t stride) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (j <= local_ny) {
        buf[j - 1] = v[static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(col)];
    }
}

__global__ void unpack_x_kernel(double* v, const double* buf, int col, int local_ny, std::size_t stride) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (j <= local_ny) {
        v[static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(col)] = buf[j - 1];
    }
}

__global__ void apply_A_kernel(
    int M, int N, int local_nx, int local_ny, int first_i, int first_j,
    std::size_t stride, double hx2, double hy2,
    const double* diag, const double* v, double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > local_nx || j > local_ny) return;

    const int gi = first_i + i - 1;
    const int gj = first_j + j - 1;
    const std::size_t k = static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(i);
    double value = diag[k] * v[k];
    if (gi > 1) value -= v[k - 1] / hx2;
    if (gi < M - 1) value -= v[k + 1] / hx2;
    if (gj > 1) value -= v[k - stride] / hy2;
    if (gj < N - 1) value -= v[k + stride] / hy2;
    out[k] = value;
}

__global__ void init_cg_kernel(
    int local_nx, int local_ny, std::size_t stride,
    const double* rhs, const double* diag, const double* Ap,
    double* r, double* z, double* p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > local_nx || j > local_ny) return;

    const std::size_t k = static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(i);
    const double rk = rhs[k] - Ap[k];
    const double zk = rk / diag[k];
    r[k] = rk;
    z[k] = zk;
    p[k] = zk;
}

__global__ void update_p_kernel(
    int local_nx, int local_ny, std::size_t stride, double beta,
    const double* z, double* p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > local_nx || j > local_ny) return;

    const std::size_t k = static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(i);
    p[k] = z[k] + beta * p[k];
}

__global__ void rollback_u_kernel(
    int local_nx, int local_ny, std::size_t stride, double alpha,
    const double* p, double* u) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (i > local_nx || j > local_ny) return;

    const std::size_t k = static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(i);
    u[k] -= alpha * p[k];
}

// Äâóõýòàïíàÿ ðåäóêöèÿ ÁÅÇ shared memory è ÁÅÇ atomicAdd(double) (ñîâìåñòèìî ñ sm_35):

__global__ void reduce_init_pair_kernel(
    int local_nx, int local_ny, std::size_t stride,
    const double* r, const double* z, const double* rhs, const double* u,
    double* tmp1, double* tmp2) {
    const std::size_t n = static_cast<std::size_t>(local_nx) * static_cast<std::size_t>(local_ny);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    double s1 = 0.0;
    double s2 = 0.0;
    for (std::size_t idx = tid; idx < n; idx += step) {
        const std::size_t j = idx / local_nx + 1;
        const std::size_t i = idx % local_nx + 1;
        const std::size_t k = j * stride + i;
        s1 += r[k] * z[k];
        s2 += (rhs[k] + r[k]) * u[k];
    }
    tmp1[tid] = s1;
    tmp2[tid] = s2;
}

__global__ void reduce_pAp_pp_kernel(
    int local_nx, int local_ny, std::size_t stride,
    const double* p, const double* Ap,
    double* tmp1, double* tmp2) {
    const std::size_t n = static_cast<std::size_t>(local_nx) * static_cast<std::size_t>(local_ny);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    double s1 = 0.0;
    double s2 = 0.0;
    for (std::size_t idx = tid; idx < n; idx += step) {
        const std::size_t j = idx / local_nx + 1;
        const std::size_t i = idx % local_nx + 1;
        const std::size_t k = j * stride + i;
        const double pk = p[k];
        s1 += pk * Ap[k];
        s2 += pk * pk;
    }
    tmp1[tid] = s1;
    tmp2[tid] = s2;
}

__global__ void update_urz_and_reduce_kernel(
    int local_nx, int local_ny, std::size_t stride, double alpha,
    const double* p, const double* Ap, const double* rhs, const double* diag,
    double* u, double* r, double* z,
    double* tmp1, double* tmp2) {
    const std::size_t n = static_cast<std::size_t>(local_nx) * static_cast<std::size_t>(local_ny);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    double s1 = 0.0;
    double s2 = 0.0;
    for (std::size_t idx = tid; idx < n; idx += step) {
        const std::size_t j = idx / local_nx + 1;
        const std::size_t i = idx % local_nx + 1;
        const std::size_t k = j * stride + i;
        const double uk = u[k] + alpha * p[k];
        const double rk = r[k] - alpha * Ap[k];
        const double zk = rk / diag[k];
        u[k] = uk;
        r[k] = rk;
        z[k] = zk;
        s1 += (rhs[k] + rk) * uk;
        s2 += rk * zk;
    }
    tmp1[tid] = s1;
    tmp2[tid] = s2;
}

__global__ void restart_rzp_and_reduce_kernel(
    int local_nx, int local_ny, std::size_t stride,
    const double* rhs, const double* diag, const double* Ap, const double* u,
    double* r, double* z, double* p,
    double* tmp1, double* tmp2) {
    const std::size_t n = static_cast<std::size_t>(local_nx) * static_cast<std::size_t>(local_ny);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    double s1 = 0.0;
    double s2 = 0.0;
    for (std::size_t idx = tid; idx < n; idx += step) {
        const std::size_t j = idx / local_nx + 1;
        const std::size_t i = idx % local_nx + 1;
        const std::size_t k = j * stride + i;
        const double rk = rhs[k] - Ap[k];
        const double zk = rk / diag[k];
        r[k] = rk;
        z[k] = zk;
        p[k] = zk;
        s1 += rk * zk;
        s2 += (rhs[k] + rk) * u[k];
    }
    tmp1[tid] = s1;
    tmp2[tid] = s2;
}

__global__ void reduce_dot_single_kernel(
    int local_nx, int local_ny, std::size_t stride,
    const double* a, const double* b, double* tmp1) {
    const std::size_t n = static_cast<std::size_t>(local_nx) * static_cast<std::size_t>(local_ny);
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;

    double s1 = 0.0;
    for (std::size_t idx = tid; idx < n; idx += step) {
        const std::size_t j = idx / local_nx + 1;
        const std::size_t i = idx % local_nx + 1;
        const std::size_t k = j * stride + i;
        s1 += a[k] * b[k];
    }
    tmp1[tid] = s1;
}

__global__ void reduce_stage2_pair_kernel(std::size_t n, const double* tmp1, const double* tmp2,
                                          double* out1, double* out2) {
    const std::size_t tid = threadIdx.x;
    const std::size_t step = blockDim.x;
    double s1 = 0.0;
    double s2 = 0.0;
    for (std::size_t idx = tid; idx < n; idx += step) {
        s1 += tmp1[idx];
        s2 += tmp2[idx];
    }
    out1[tid] = s1;
    out2[tid] = s2;
}

__global__ void reduce_stage2_single_kernel(std::size_t n, const double* tmp1, double* out1) {
    const std::size_t tid = threadIdx.x;
    const std::size_t step = blockDim.x;
    double s1 = 0.0;
    for (std::size_t idx = tid; idx < n; idx += step) {
        s1 += tmp1[idx];
    }
    out1[tid] = s1;
}

// ==================== ÊËÀÑÑ ÐÅØÀÒÅËß ====================

class GPUSolver {
public:
    GPUSolver(int M_, int N_, MPI_Comm comm_, int px_, int py_, int cx_, int cy_)
        : M(M_), N(N_), comm(comm_),
          global_nx(M_ - 1), global_ny(N_ - 1),
          local_nx(block_size(global_nx, px_, cx_)),
          local_ny(block_size(global_ny, py_, cy_)),
          first_i(block_start(global_nx, px_, cx_) + 1),
          first_j(block_start(global_ny, py_, cy_) + 1),
          stride(static_cast<std::size_t>(local_nx) + 2),
          total_size(stride * (static_cast<std::size_t>(local_ny) + 2)),
          hx(4.0 / M_), hy(4.0 / N_), cell_area(hx * hy),
          eps(std::max(hx, hy) * std::max(hx, hy)),
          q_fictitious(1.0 / (eps * eps)),
          left(MPI_PROC_NULL), right(MPI_PROC_NULL), down(MPI_PROC_NULL), up(MPI_PROC_NULL),
          send_x_left(local_ny), send_x_right(local_ny),
          recv_x_left(local_ny), recv_x_right(local_ny),
          send_y_down(local_nx), send_y_up(local_nx),
          recv_y_down(local_nx), recv_y_up(local_nx),
          h_out1(STAGE2_THREADS), h_out2(STAGE2_THREADS) {
        int source = MPI_PROC_NULL;
        int destination = MPI_PROC_NULL;
        MPI_Cart_shift(comm, 1, 1, &source, &destination);
        left = source;
        right = destination;
        MPI_Cart_shift(comm, 0, 1, &source, &destination);
        down = source;
        up = destination;

        const std::size_t bytes = total_size * sizeof(double);
        CUDA_CHECK(cudaMalloc(&d_rhs, bytes));
        CUDA_CHECK(cudaMalloc(&d_diag, bytes));
        CUDA_CHECK(cudaMalloc(&d_u, bytes));
        CUDA_CHECK(cudaMalloc(&d_r, bytes));
        CUDA_CHECK(cudaMalloc(&d_z, bytes));
        CUDA_CHECK(cudaMalloc(&d_p, bytes));
        CUDA_CHECK(cudaMalloc(&d_Ap, bytes));

        CUDA_CHECK(cudaMemset(d_rhs, 0, bytes));
        CUDA_CHECK(cudaMemset(d_diag, 0, bytes));
        CUDA_CHECK(cudaMemset(d_u, 0, bytes));
        CUDA_CHECK(cudaMemset(d_r, 0, bytes));
        CUDA_CHECK(cudaMemset(d_z, 0, bytes));
        CUDA_CHECK(cudaMemset(d_p, 0, bytes));
        CUDA_CHECK(cudaMemset(d_Ap, 0, bytes));

        const std::size_t xbuf_bytes = static_cast<std::size_t>(local_ny) * sizeof(double);
        CUDA_CHECK(cudaMalloc(&d_send_x_left, xbuf_bytes));
        CUDA_CHECK(cudaMalloc(&d_send_x_right, xbuf_bytes));
        CUDA_CHECK(cudaMalloc(&d_recv_x_left, xbuf_bytes));
        CUDA_CHECK(cudaMalloc(&d_recv_x_right, xbuf_bytes));

        CUDA_CHECK(cudaMalloc(&d_tmp1, RED_TOTAL * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_tmp2, RED_TOTAL * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_out1, STAGE2_THREADS * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_out2, STAGE2_THREADS * sizeof(double)));

        dim3 block2d(16, 16);
        dim3 grid2d((local_nx + 15) / 16, (local_ny + 15) / 16);
        build_system_kernel<<<grid2d, block2d>>>(
            M, N, local_nx, local_ny, first_i, first_j,
            stride, hx, hy, cell_area, q_fictitious, d_rhs, d_diag);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    int solve(double delta, int& iterations, int& restarts, bool& converged,
              long long max_iters_limit, double& time_compute, double& time_h2d, double& time_comm) {
        const long long default_max = static_cast<long long>(global_nx) * global_ny;
        const long long max_iterations =
            (max_iters_limit > 0) ? std::min(default_max, max_iters_limit) : default_max;
        const int max_restarts = 10;
        iterations = 0;
        restarts = 0;
        converged = false;

        dim3 block2d(16, 16);
        dim3 grid2d((local_nx + 15) / 16, (local_ny + 15) / 16);

        apply_A(d_u, d_Ap, time_compute, time_h2d, time_comm);

        auto t_k = Clock::now();
        init_cg_kernel<<<grid2d, block2d>>>(local_nx, local_ny, stride, d_rhs, d_diag, d_Ap, d_r, d_z, d_p);
        reduce_init_pair_kernel<<<RED_BLOCKS, RED_THREADS>>>(
            local_nx, local_ny, stride, d_r, d_z, d_rhs, d_u, d_tmp1, d_tmp2);
        reduce_stage2_pair_kernel<<<1, STAGE2_THREADS>>>(RED_TOTAL, d_tmp1, d_tmp2, d_out1, d_out2);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        time_compute += elapsed_seconds(t_k, Clock::now());

        double local_rz = 0.0;
        double local_functional = 0.0;
        finish_pair_reduction(local_rz, local_functional, time_h2d);

        double rz = 0.0;
        double previous_functional = 0.0;
        mpi_reduce_pair(local_rz, local_functional, rz, previous_functional, time_comm);
        previous_functional *= -0.5;

        while (iterations < max_iterations) {
            apply_A(d_p, d_Ap, time_compute, time_h2d, time_comm);

            t_k = Clock::now();
            reduce_pAp_pp_kernel<<<RED_BLOCKS, RED_THREADS>>>(
                local_nx, local_ny, stride, d_p, d_Ap, d_tmp1, d_tmp2);
            reduce_stage2_pair_kernel<<<1, STAGE2_THREADS>>>(RED_TOTAL, d_tmp1, d_tmp2, d_out1, d_out2);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            time_compute += elapsed_seconds(t_k, Clock::now());

            double local_denominator = 0.0;
            double local_p_norm = 0.0;
            finish_pair_reduction(local_denominator, local_p_norm, time_h2d);

            double denominator = 0.0;
            double p_norm = 0.0;
            mpi_reduce_pair(local_denominator, local_p_norm, denominator, p_norm, time_comm);

            if (std::fabs(denominator) < 1.0e-30 || std::fabs(rz) < 1.0e-30) {
                converged = true;
                break;
            }

            const double alpha = rz / denominator;
            const double change_norm = std::fabs(alpha) * std::sqrt(cell_area * p_norm);

            t_k = Clock::now();
            update_urz_and_reduce_kernel<<<RED_BLOCKS, RED_THREADS>>>(
                local_nx, local_ny, stride, alpha,
                d_p, d_Ap, d_rhs, d_diag, d_u, d_r, d_z, d_tmp1, d_tmp2);
            reduce_stage2_pair_kernel<<<1, STAGE2_THREADS>>>(RED_TOTAL, d_tmp1, d_tmp2, d_out1, d_out2);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            time_compute += elapsed_seconds(t_k, Clock::now());

            local_functional = 0.0;
            local_rz = 0.0;
            finish_pair_reduction(local_functional, local_rz, time_h2d);

            double current_functional = 0.0;
            double rz_new = 0.0;
            mpi_reduce_pair(local_functional, local_rz, current_functional, rz_new, time_comm);
            current_functional *= -0.5;

            const double functional_tolerance =
                1.0e-12 * std::max(1.0, std::fabs(previous_functional));

            if (current_functional > previous_functional + functional_tolerance) {
                t_k = Clock::now();
                rollback_u_kernel<<<grid2d, block2d>>>(local_nx, local_ny, stride, alpha, d_p, d_u);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                time_compute += elapsed_seconds(t_k, Clock::now());

                apply_A(d_u, d_Ap, time_compute, time_h2d, time_comm);

                t_k = Clock::now();
                restart_rzp_and_reduce_kernel<<<RED_BLOCKS, RED_THREADS>>>(
                    local_nx, local_ny, stride, d_rhs, d_diag, d_Ap, d_u,
                    d_r, d_z, d_p, d_tmp1, d_tmp2);
                reduce_stage2_pair_kernel<<<1, STAGE2_THREADS>>>(RED_TOTAL, d_tmp1, d_tmp2, d_out1, d_out2);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaDeviceSynchronize());
                time_compute += elapsed_seconds(t_k, Clock::now());

                finish_pair_reduction(local_rz, local_functional, time_h2d);
                mpi_reduce_pair(local_rz, local_functional, rz, previous_functional, time_comm);
                previous_functional *= -0.5;
                ++restarts;
                if (restarts >= max_restarts) break;
                continue;
            }

            ++iterations;
            previous_functional = current_functional;
            if (change_norm < delta) {
                converged = true;
                break;
            }

            const double beta = rz_new / rz;
            t_k = Clock::now();
            update_p_kernel<<<grid2d, block2d>>>(local_nx, local_ny, stride, beta, d_z, d_p);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            time_compute += elapsed_seconds(t_k, Clock::now());

            rz = rz_new;
        }
        return 0;
    }

    double residual_norm(double& time_compute, double& time_h2d, double& time_comm) {
        return std::sqrt(gpu_dot(d_r, d_r, time_compute, time_h2d, time_comm));
    }

    double final_functional(double& time_compute, double& time_h2d, double& time_comm) {
        auto t_k = Clock::now();
        reduce_init_pair_kernel<<<RED_BLOCKS, RED_THREADS>>>(
            local_nx, local_ny, stride, d_r, d_z, d_rhs, d_u, d_tmp1, d_tmp2);
        reduce_stage2_pair_kernel<<<1, STAGE2_THREADS>>>(RED_TOTAL, d_tmp1, d_tmp2, d_out1, d_out2);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        time_compute += elapsed_seconds(t_k, Clock::now());

        double dummy = 0.0;
        double local_sum = 0.0;
        finish_pair_reduction(dummy, local_sum, time_h2d);

        const auto t_m = Clock::now();
        double global_sum = 0.0;
        MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
        time_comm += elapsed_seconds(t_m, Clock::now());
        return -0.5 * global_sum;
    }

    std::vector<GridPoint> make_output_points() const {
        std::vector<double> h_u(total_size, 0.0);
        CUDA_CHECK(cudaMemcpy(h_u.data(), d_u, total_size * sizeof(double), cudaMemcpyDeviceToHost));
        std::vector<GridPoint> points;
        points.reserve(static_cast<std::size_t>(local_nx) * local_ny);
        for (int j = 1; j <= local_ny; ++j) {
            for (int i = 1; i <= local_nx; ++i) {
                const int gi = first_i + i - 1;
                const int gj = first_j + j - 1;
                points.push_back({gi, gj, h_u[static_cast<std::size_t>(j) * stride + i]});
            }
        }
        return points;
    }

    int local_count() const { return local_nx * local_ny; }

    void release() {
        if (d_rhs) { cudaFree(d_rhs); d_rhs = nullptr; }
        if (d_diag) { cudaFree(d_diag); d_diag = nullptr; }
        if (d_u) { cudaFree(d_u); d_u = nullptr; }
        if (d_r) { cudaFree(d_r); d_r = nullptr; }
        if (d_z) { cudaFree(d_z); d_z = nullptr; }
        if (d_p) { cudaFree(d_p); d_p = nullptr; }
        if (d_Ap) { cudaFree(d_Ap); d_Ap = nullptr; }
        if (d_send_x_left) { cudaFree(d_send_x_left); d_send_x_left = nullptr; }
        if (d_send_x_right) { cudaFree(d_send_x_right); d_send_x_right = nullptr; }
        if (d_recv_x_left) { cudaFree(d_recv_x_left); d_recv_x_left = nullptr; }
        if (d_recv_x_right) { cudaFree(d_recv_x_right); d_recv_x_right = nullptr; }
        if (d_tmp1) { cudaFree(d_tmp1); d_tmp1 = nullptr; }
        if (d_tmp2) { cudaFree(d_tmp2); d_tmp2 = nullptr; }
        if (d_out1) { cudaFree(d_out1); d_out1 = nullptr; }
        if (d_out2) { cudaFree(d_out2); d_out2 = nullptr; }
    }

    ~GPUSolver() { release(); }

private:
    static const int RED_BLOCKS = 448;
    static const int RED_THREADS = 256;
    static const std::size_t RED_TOTAL = static_cast<std::size_t>(RED_BLOCKS) * RED_THREADS;
    static const int STAGE2_THREADS = 256;

    int M, N;
    MPI_Comm comm;
    int global_nx, global_ny, local_nx, local_ny, first_i, first_j;
    std::size_t stride, total_size;
    double hx, hy, cell_area, eps, q_fictitious;
    int left, right, down, up;

    double *d_rhs = nullptr, *d_diag = nullptr, *d_u = nullptr;
    double *d_r = nullptr, *d_z = nullptr, *d_p = nullptr, *d_Ap = nullptr;
    double *d_send_x_left = nullptr, *d_send_x_right = nullptr;
    double *d_recv_x_left = nullptr, *d_recv_x_right = nullptr;
    double *d_tmp1 = nullptr, *d_tmp2 = nullptr, *d_out1 = nullptr, *d_out2 = nullptr;

    std::vector<double> send_x_left, send_x_right, recv_x_left, recv_x_right;
    std::vector<double> send_y_down, send_y_up, recv_y_down, recv_y_up;
    std::vector<double> h_out1, h_out2;

    std::size_t id(int i, int j) const {
        return static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(i);
    }

    void exchange_halo(double* d_v, double& time_compute, double& time_h2d, double& time_comm) {
        if (left == MPI_PROC_NULL && right == MPI_PROC_NULL &&
            down == MPI_PROC_NULL && up == MPI_PROC_NULL) {
            return;
        }

        const int pack_blocks = (local_ny + 255) / 256;
        if (left != MPI_PROC_NULL || right != MPI_PROC_NULL) {
            const auto t_k = Clock::now();
            if (left != MPI_PROC_NULL)
                pack_x_kernel<<<pack_blocks, 256>>>(d_v, d_send_x_left, 1, local_ny, stride);
            if (right != MPI_PROC_NULL)
                pack_x_kernel<<<pack_blocks, 256>>>(d_v, d_send_x_right, local_nx, local_ny, stride);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            time_compute += elapsed_seconds(t_k, Clock::now());
        }

        const auto t_d2h = Clock::now();
        const std::size_t xbytes = static_cast<std::size_t>(local_ny) * sizeof(double);
        const std::size_t ybytes = static_cast<std::size_t>(local_nx) * sizeof(double);
        if (left != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(send_x_left.data(), d_send_x_left, xbytes, cudaMemcpyDeviceToHost));
        if (right != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(send_x_right.data(), d_send_x_right, xbytes, cudaMemcpyDeviceToHost));
        if (down != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(send_y_down.data(), d_v + id(1, 1), ybytes, cudaMemcpyDeviceToHost));
        if (up != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(send_y_up.data(), d_v + id(1, local_ny), ybytes, cudaMemcpyDeviceToHost));
        time_h2d += elapsed_seconds(t_d2h, Clock::now());

        const auto t_mpi = Clock::now();
        MPI_Request reqs[8];
        int nreq = 0;

        if (left != MPI_PROC_NULL)
            MPI_Irecv(recv_x_left.data(), local_ny, MPI_DOUBLE, left, 10, comm, &reqs[nreq++]);
        if (right != MPI_PROC_NULL)
            MPI_Irecv(recv_x_right.data(), local_ny, MPI_DOUBLE, right, 11, comm, &reqs[nreq++]);
        if (down != MPI_PROC_NULL)
            MPI_Irecv(recv_y_down.data(), local_nx, MPI_DOUBLE, down, 20, comm, &reqs[nreq++]);
        if (up != MPI_PROC_NULL)
            MPI_Irecv(recv_y_up.data(), local_nx, MPI_DOUBLE, up, 21, comm, &reqs[nreq++]);

        if (left != MPI_PROC_NULL)
            MPI_Isend(send_x_left.data(), local_ny, MPI_DOUBLE, left, 11, comm, &reqs[nreq++]);
        if (right != MPI_PROC_NULL)
            MPI_Isend(send_x_right.data(), local_ny, MPI_DOUBLE, right, 10, comm, &reqs[nreq++]);
        if (down != MPI_PROC_NULL)
            MPI_Isend(send_y_down.data(), local_nx, MPI_DOUBLE, down, 21, comm, &reqs[nreq++]);
        if (up != MPI_PROC_NULL)
            MPI_Isend(send_y_up.data(), local_nx, MPI_DOUBLE, up, 20, comm, &reqs[nreq++]);

        if (nreq > 0)
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);
        time_comm += elapsed_seconds(t_mpi, Clock::now());

        const auto t_h2d_copy = Clock::now();
        if (left != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(d_recv_x_left, recv_x_left.data(), xbytes, cudaMemcpyHostToDevice));
        if (right != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(d_recv_x_right, recv_x_right.data(), xbytes, cudaMemcpyHostToDevice));
        if (down != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(d_v + id(1, 0), recv_y_down.data(), ybytes, cudaMemcpyHostToDevice));
        if (up != MPI_PROC_NULL)
            CUDA_CHECK(cudaMemcpy(d_v + id(1, local_ny + 1), recv_y_up.data(), ybytes, cudaMemcpyHostToDevice));
        time_h2d += elapsed_seconds(t_h2d_copy, Clock::now());

        if (left != MPI_PROC_NULL || right != MPI_PROC_NULL) {
            const auto t_k = Clock::now();
            if (left != MPI_PROC_NULL)
                unpack_x_kernel<<<pack_blocks, 256>>>(d_v, d_recv_x_left, 0, local_ny, stride);
            if (right != MPI_PROC_NULL)
                unpack_x_kernel<<<pack_blocks, 256>>>(d_v, d_recv_x_right, local_nx + 1, local_ny, stride);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            time_compute += elapsed_seconds(t_k, Clock::now());
        }
    }

    void apply_A(double* d_v, double* d_out, double& time_compute, double& time_h2d, double& time_comm) {
        exchange_halo(d_v, time_compute, time_h2d, time_comm);

        const auto t_k = Clock::now();
        dim3 block2d(16, 16);
        dim3 grid2d((local_nx + 15) / 16, (local_ny + 15) / 16);
        apply_A_kernel<<<grid2d, block2d>>>(
            M, N, local_nx, local_ny, first_i, first_j,
            stride, hx * hx, hy * hy, d_diag, d_v, d_out);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        time_compute += elapsed_seconds(t_k, Clock::now());
    }

    void finish_pair_reduction(double& out1, double& out2, double& time_h2d) {
        const auto t_d2h = Clock::now();
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out1, STAGE2_THREADS * sizeof(double), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out2.data(), d_out2, STAGE2_THREADS * sizeof(double), cudaMemcpyDeviceToHost));
        double s1 = 0.0, s2 = 0.0;
        for (int i = 0; i < STAGE2_THREADS; ++i) {
            s1 += h_out1[i];
            s2 += h_out2[i];
        }
        out1 = s1;
        out2 = s2;
        time_h2d += elapsed_seconds(t_d2h, Clock::now());
    }

    void mpi_reduce_pair(double local_a, double local_b, double& global_a, double& global_b,
                         double& time_comm) const {
        const auto t_m = Clock::now();
        double local_values[2] = {local_a, local_b};
        double global_values[2] = {0.0, 0.0};
        MPI_Allreduce(local_values, global_values, 2, MPI_DOUBLE, MPI_SUM, comm);
        global_a = global_values[0];
        global_b = global_values[1];
        time_comm += elapsed_seconds(t_m, Clock::now());
    }

    double gpu_dot(const double* d_a, const double* d_b,
                   double& time_compute, double& time_h2d, double& time_comm) {
        const auto t_k = Clock::now();
        reduce_dot_single_kernel<<<RED_BLOCKS, RED_THREADS>>>(local_nx, local_ny, stride, d_a, d_b, d_tmp1);
        reduce_stage2_single_kernel<<<1, STAGE2_THREADS>>>(RED_TOTAL, d_tmp1, d_out1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        time_compute += elapsed_seconds(t_k, Clock::now());

        const auto t_d2h = Clock::now();
        CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out1, STAGE2_THREADS * sizeof(double), cudaMemcpyDeviceToHost));
        double local_sum = 0.0;
        for (int i = 0; i < STAGE2_THREADS; ++i) local_sum += h_out1[i];
        time_h2d += elapsed_seconds(t_d2h, Clock::now());

        const auto t_m = Clock::now();
        double global_sum = 0.0;
        MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
        time_comm += elapsed_seconds(t_m, Clock::now());
        return global_sum;
    }
};

static bool write_solution(const std::string& filename, int M, int N,
                           const std::vector<GridPoint>& local_points,
                           int local_count, int rank, MPI_Comm comm) {
    int processes = 1;
    MPI_Comm_size(comm, &processes);

    std::vector<int> counts(rank == 0 ? processes : 0);
    MPI_Gather(&local_count, 1, MPI_INT,
               rank == 0 ? counts.data() : nullptr, 1, MPI_INT, 0, comm);

    std::vector<int> byte_counts(rank == 0 ? processes : 0);
    std::vector<int> displacements(rank == 0 ? processes : 0);
    std::vector<GridPoint> all_points;
    if (rank == 0) {
        int total_bytes = 0;
        for (int r = 0; r < processes; ++r) {
            byte_counts[r] = counts[r] * static_cast<int>(sizeof(GridPoint));
            displacements[r] = total_bytes;
            total_bytes += byte_counts[r];
        }
        all_points.resize(static_cast<std::size_t>(total_bytes) / sizeof(GridPoint));
    }

    const int send_bytes = static_cast<int>(local_points.size() * sizeof(GridPoint));
    MPI_Gatherv(local_points.empty() ? nullptr : const_cast<GridPoint*>(local_points.data()),
                send_bytes, MPI_BYTE,
                rank == 0 ? all_points.data() : nullptr,
                rank == 0 ? byte_counts.data() : nullptr,
                rank == 0 ? displacements.data() : nullptr,
                MPI_BYTE, 0, comm);

    bool success = true;
    if (rank == 0) {
        std::vector<double> values(static_cast<std::size_t>(M + 1) * (N + 1), 0.0);
        for (const GridPoint& point : all_points)
            values[static_cast<std::size_t>(point.j) * (M + 1) + point.i] = point.value;

        std::ofstream out(filename.c_str());
        if (!out) {
            success = false;
        } else {
            out << "x,y,u\n" << std::setprecision(17);
            for (int j = 0; j <= N; ++j) {
                for (int i = 0; i <= M; ++i) {
                    const double x = -2.0 + 4.0 * i / M;
                    const double y = -2.0 + 4.0 * j / N;
                    double value;
                    if (i == 0 || i == M || j == 0 || j == N)
                        value = phi(x, y);
                    else
                        value = values[static_cast<std::size_t>(j) * (M + 1) + i];
                    out << x << ',' << y << ',' << value << '\n';
                }
            }
        }
    }

    int ok = success ? 1 : 0;
    MPI_Bcast(&ok, 1, MPI_INT, 0, comm);
    return ok == 1;
}

int main(int argc, char** argv) {
    const auto t_total_start = Clock::now();
    const auto t_init_start = Clock::now();

    MPI_Init(&argc, &argv);

    int rank = 0;
    int processes = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    int M = 80;
    int N = 80;
    std::string output = "solution_gpu.csv";
    if (argc > 1) M = std::atoi(argv[1]);
    if (argc > 2) N = std::atoi(argv[2]);
    if (argc > 3) output = argv[3];
    long long max_iters = -1;
    if (argc > 4) max_iters = std::atoll(argv[4]);

    if (M < 2 || N < 2) {
        if (rank == 0) std::cerr << "Usage: mpiexec -np P ./solver_gpu M N [output.csv|none] [max_iters]\n";
        MPI_Finalize();
        return 1;
    }

    MPI_Comm node_comm = MPI_COMM_NULL;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node_comm);
    int local_rank = 0;
    MPI_Comm_rank(node_comm, &local_rank);
    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        if (rank == 0) std::cerr << "No CUDA devices available.\n";
        MPI_Comm_free(&node_comm);
        MPI_Finalize();
        return 4;
    }
    CUDA_CHECK(cudaSetDevice(local_rank % device_count));
    CUDA_CHECK(cudaFree(0));
    MPI_Comm_free(&node_comm);

    const ProcessGrid process_grid = choose_process_grid(M, N, processes);
    if (process_grid.px == 0 || process_grid.py == 0) {
        if (rank == 0)
            std::cerr << "Cannot create a balanced 2D process grid with local block aspect ratio in [1/2, 2].\n";
        MPI_Finalize();
        return 2;
    }

    int dims[2] = {process_grid.py, process_grid.px};
    int periods[2] = {0, 0};
    MPI_Comm cart = MPI_COMM_NULL;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);

    int coords[2] = {0, 0};
    int cart_rank = 0;
    MPI_Comm_rank(cart, &cart_rank);
    MPI_Cart_coords(cart, cart_rank, 2, coords);

    GPUSolver solver(M, N, cart, process_grid.px, process_grid.py, coords[1], coords[0]);
    const double local_init = elapsed_seconds(t_init_start, Clock::now());

    int iterations = 0;
    int restarts = 0;
    bool converged = false;
    double local_compute = 0.0;
    double local_h2d = 0.0;
    double local_comm = 0.0;

    solver.solve(1.0e-8, iterations, restarts, converged, max_iters, local_compute, local_h2d, local_comm);

    const double final_functional = solver.final_functional(local_compute, local_h2d, local_comm);
    const double residual = solver.residual_norm(local_compute, local_h2d, local_comm);
    const bool skip_output = (output == "none");
    const std::vector<GridPoint> local_points = skip_output
        ? std::vector<GridPoint>()
        : solver.make_output_points();
    const bool file_ok = skip_output
        ? true
        : write_solution(output, M, N, local_points,
                         solver.local_count(), cart_rank, cart);

    const auto t_fin_start = Clock::now();
    solver.release();
    MPI_Comm_free(&cart);
    const double local_finalize = elapsed_seconds(t_fin_start, Clock::now());
    const double local_total = elapsed_seconds(t_total_start, Clock::now());

    double time_init = 0.0, time_compute = 0.0, time_h2d = 0.0;
    double time_comm = 0.0, time_finalize = 0.0, time_total = 0.0;
    MPI_Reduce(&local_init, &time_init, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_compute, &time_compute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_h2d, &time_h2d, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_comm, &time_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_finalize, &time_finalize, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total, &time_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        std::cout << "Variant 19, MPI+CUDA\n";
        std::cout << "Grid: " << M << " x " << N << "\n";
        std::cout << "Processes (GPUs): " << processes << "\n";
        std::cout << "Process grid: " << process_grid.px << " x " << process_grid.py << "\n";
        std::cout << "Iterations: " << iterations << "\n";
        std::cout << "Restarts due to functional growth: " << restarts << "\n";
        std::cout << std::setprecision(12);
        std::cout << "Final functional J: " << final_functional << "\n";
        std::cout << "Converged by criterion (16): " << (converged ? "yes" : "no") << "\n";
        std::cout << "Residual norm: " << residual << "\n";
        std::cout << "Time total (seconds): " << time_total << "\n";
        std::cout << "Time init (seconds): " << time_init << "\n";
        std::cout << "Time compute kernels (seconds): " << time_compute << "\n";
        std::cout << "Time H2D/D2H (seconds): " << time_h2d << "\n";
        std::cout << "Time comm (seconds): " << time_comm << "\n";
        std::cout << "Time finalize (seconds): " << time_finalize << "\n";
        std::cout << "Output file: " << output << "\n";
        if (!file_ok) std::cerr << "Cannot write output file: " << output << "\n";
    }

    MPI_Finalize();
    return file_ok ? 0 : 3;
}