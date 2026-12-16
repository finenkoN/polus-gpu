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

#ifdef _OPENMP
#include <omp.h>
#define PRAGMA_OMP(x) _Pragma(#x)
#else
static inline int omp_get_max_threads() { return 1; }
#define PRAGMA_OMP(x)
#endif

using Clock = std::chrono::steady_clock;

static double elapsed_seconds(const Clock::time_point& start, const Clock::time_point& end) {
    return std::chrono::duration<double>(end - start).count();
}

struct ProcessGrid {
    int px;
    int py;
};

struct GridPoint {
    int i;
    int j;
    double value;
};

static double phi(double x, double y) {
    return std::sin(x + y);
}

static double circle_primitive(double x) {
    x = std::max(-1.0, std::min(1.0, x));
    return 0.5 * (x * std::sqrt(std::max(0.0, 1.0 - x * x)) + std::asin(x));
}

static double x_limit(double y) {
    if (y <= 1.0) return 0.0;
    if (y >= 2.0) return 1.0;
    return std::sqrt(std::max(0.0, 1.0 - (2.0 - y) * (2.0 - y)));
}

static double fictitious_area(double xl, double xr, double yl, double yr) {
    if (yr <= 1.0 || xl >= 1.0 || xr <= -1.0) return 0.0;

    const double hy = yr - yl;
    const double tl = x_limit(yl);
    const double tr = x_limit(yr);

    double left = std::max(xl, -tl);
    double right = std::min(xr, tl);
    double area = std::max(0.0, right - left) * hy;

    const auto transition_area = [&](double a, double b) {
        if (b <= a) return 0.0;
        return (yr - 2.0) * (b - a) + circle_primitive(b) - circle_primitive(a);
    };

    left = std::max(xl, tl);
    right = std::min(xr, tr);
    area += transition_area(left, right);

    left = std::max(xl, -tr);
    right = std::min(xr, -tl);
    area += transition_area(left, right);

    const double cell_area = (xr - xl) * hy;
    return std::max(0.0, std::min(cell_area, area));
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

class LocalSolver {
public:
    LocalSolver(int M_, int N_, MPI_Comm comm_, int px_, int py_, int cx_, int cy_)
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
          rhs(total_size, 0.0),
          diag(total_size, 0.0),
          u(total_size, 0.0),
          r(total_size, 0.0),
          z(total_size, 0.0),
          p(total_size, 0.0),
          Ap(total_size, 0.0),
          send_x_left(local_ny), send_x_right(local_ny),
          recv_x_left(local_ny), recv_x_right(local_ny) {
        int source = MPI_PROC_NULL;
        int destination = MPI_PROC_NULL;
        MPI_Cart_shift(comm, 1, 1, &source, &destination);
        left = source;
        right = destination;
        MPI_Cart_shift(comm, 0, 1, &source, &destination);
        down = source;
        up = destination;
        build_system();
    }

    int solve(double delta, int& iterations, int& restarts, bool& converged,
              long long max_iters_limit, double& time_compute, double& time_comm) {
        const long long default_max = static_cast<long long>(global_nx) * global_ny;
        const long long max_iterations =
            (max_iters_limit > 0) ? std::min(default_max, max_iters_limit) : default_max;
        const int max_restarts = 10;
        iterations = 0;
        restarts = 0;
        converged = false;

        apply_A(u, Ap, time_compute, time_comm);

        auto t_c = Clock::now();
        PRAGMA_OMP(omp parallel for collapse(2) schedule(static))
        for (int j = 1; j <= local_ny; ++j) {
            for (int i = 1; i <= local_nx; ++i) {
                const std::size_t k = id(i, j);
                r[k] = rhs[k] - Ap[k];
                z[k] = r[k] / diag[k];
                p[k] = z[k];
            }
        }

        double local_rz = 0.0;
        double local_functional = 0.0;
        PRAGMA_OMP(omp parallel for collapse(2) reduction(+: local_rz, local_functional) schedule(static))
        for (int j = 1; j <= local_ny; ++j) {
            for (int i = 1; i <= local_nx; ++i) {
                const std::size_t k = id(i, j);
                local_rz += r[k] * z[k];
                local_functional += (rhs[k] + r[k]) * u[k];
            }
        }
        time_compute += elapsed_seconds(t_c, Clock::now());

        double rz = 0.0;
        double previous_functional = 0.0;
        reduce_pair(local_rz, local_functional, rz, previous_functional, time_comm);
        previous_functional *= -0.5;

        while (iterations < max_iterations) {
            apply_A(p, Ap, time_compute, time_comm);

            t_c = Clock::now();
            double local_denominator = 0.0;
            double local_p_norm = 0.0;
            PRAGMA_OMP(omp parallel for collapse(2) reduction(+: local_denominator, local_p_norm) schedule(static))
            for (int j = 1; j <= local_ny; ++j) {
                for (int i = 1; i <= local_nx; ++i) {
                    const std::size_t k = id(i, j);
                    local_denominator += p[k] * Ap[k];
                    local_p_norm += p[k] * p[k];
                }
            }
            time_compute += elapsed_seconds(t_c, Clock::now());

            double denominator = 0.0;
            double p_norm = 0.0;
            reduce_pair(local_denominator, local_p_norm, denominator, p_norm, time_comm);
            if (std::fabs(denominator) < 1.0e-30 || std::fabs(rz) < 1.0e-30) {
                converged = true;
                break;
            }

            const double alpha = rz / denominator;
            const double change_norm = std::fabs(alpha) * std::sqrt(cell_area * p_norm);

            t_c = Clock::now();
            local_functional = 0.0;
            local_rz = 0.0;
            PRAGMA_OMP(omp parallel for collapse(2) reduction(+: local_functional, local_rz) schedule(static))
            for (int j = 1; j <= local_ny; ++j) {
                for (int i = 1; i <= local_nx; ++i) {
                    const std::size_t k = id(i, j);
                    u[k] += alpha * p[k];
                    r[k] -= alpha * Ap[k];
                    z[k] = r[k] / diag[k];
                    local_functional += (rhs[k] + r[k]) * u[k];
                    local_rz += r[k] * z[k];
                }
            }
            time_compute += elapsed_seconds(t_c, Clock::now());

            double current_functional = 0.0;
            double rz_new = 0.0;
            reduce_pair(local_functional, local_rz, current_functional, rz_new, time_comm);
            current_functional *= -0.5;

            const double functional_tolerance =
                1.0e-12 * std::max(1.0, std::fabs(previous_functional));

            if (current_functional > previous_functional + functional_tolerance) {
                t_c = Clock::now();
                PRAGMA_OMP(omp parallel for collapse(2) schedule(static))
                for (int j = 1; j <= local_ny; ++j) {
                    for (int i = 1; i <= local_nx; ++i) {
                        const std::size_t k = id(i, j);
                        u[k] -= alpha * p[k];
                    }
                }
                time_compute += elapsed_seconds(t_c, Clock::now());

                apply_A(u, Ap, time_compute, time_comm);

                t_c = Clock::now();
                local_rz = 0.0;
                local_functional = 0.0;
                PRAGMA_OMP(omp parallel for collapse(2) reduction(+: local_rz, local_functional) schedule(static))
                for (int j = 1; j <= local_ny; ++j) {
                    for (int i = 1; i <= local_nx; ++i) {
                        const std::size_t k = id(i, j);
                        r[k] = rhs[k] - Ap[k];
                        z[k] = r[k] / diag[k];
                        p[k] = z[k];
                        local_rz += r[k] * z[k];
                        local_functional += (rhs[k] + r[k]) * u[k];
                    }
                }
                time_compute += elapsed_seconds(t_c, Clock::now());

                reduce_pair(local_rz, local_functional, rz, previous_functional, time_comm);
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
            t_c = Clock::now();
            PRAGMA_OMP(omp parallel for collapse(2) schedule(static))
            for (int j = 1; j <= local_ny; ++j) {
                for (int i = 1; i <= local_nx; ++i) {
                    const std::size_t k = id(i, j);
                    p[k] = z[k] + beta * p[k];
                }
            }
            time_compute += elapsed_seconds(t_c, Clock::now());

            rz = rz_new;
        }
        return 0;
    }

    double residual_norm(double& time_compute, double& time_comm) const {
        return std::sqrt(dot(r, r, time_compute, time_comm));
    }

    double final_functional(double& time_compute, double& time_comm) const {
        return functional(u, r, time_compute, time_comm);
    }

    std::vector<GridPoint> make_output_points() const {
        std::vector<GridPoint> points;
        points.reserve(static_cast<std::size_t>(local_nx) * local_ny);
        for (int j = 1; j <= local_ny; ++j) {
            for (int i = 1; i <= local_nx; ++i) {
                const int gi = first_i + i - 1;
                const int gj = first_j + j - 1;
                points.push_back({gi, gj, u[id(i, j)]});
            }
        }
        return points;
    }

    int local_count() const { return local_nx * local_ny; }

    void release() {
        std::vector<double>().swap(rhs);
        std::vector<double>().swap(diag);
        std::vector<double>().swap(u);
        std::vector<double>().swap(r);
        std::vector<double>().swap(z);
        std::vector<double>().swap(p);
        std::vector<double>().swap(Ap);
        std::vector<double>().swap(send_x_left);
        std::vector<double>().swap(send_x_right);
        std::vector<double>().swap(recv_x_left);
        std::vector<double>().swap(recv_x_right);
    }

private:
    int M, N;
    MPI_Comm comm;
    int global_nx, global_ny, local_nx, local_ny, first_i, first_j;
    std::size_t stride, total_size;
    double hx, hy, cell_area, eps, q_fictitious;
    int left, right, down, up;
    std::vector<double> rhs, diag, u, r, z, p, Ap;
    std::vector<double> send_x_left, send_x_right, recv_x_left, recv_x_right;

    std::size_t id(int i, int j) const {
        return static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(i);
    }
    double xcoord(int i) const { return -2.0 + i * hx; }
    double ycoord(int j) const { return -2.0 + j * hy; }

    void build_system() {
        const double hx2 = hx * hx;
        const double hy2 = hy * hy;
        PRAGMA_OMP(omp parallel for collapse(2) schedule(static))
        for (int j = 1; j <= local_ny; ++j) {
            for (int i = 1; i <= local_nx; ++i) {
                const int gj = first_j + j - 1;
                const double y = ycoord(gj);
                const double yl = y - 0.5 * hy;
                const double yr = y + 0.5 * hy;
                const int gi = first_i + i - 1;
                const double x = xcoord(gi);
                const double xl = x - 0.5 * hx;
                const double xr = x + 0.5 * hx;
                const std::size_t k = id(i, j);

                const double area_fict = fictitious_area(xl, xr, yl, yr);
                const double fict_fraction = area_fict / cell_area;
                const double domain_fraction = 1.0 - fict_fraction;
                const double q = fict_fraction * q_fictitious;
                double rhs_val = domain_fraction + q * phi(x, y);

                if (gi == 1) rhs_val += phi(xcoord(0), y) / hx2;
                if (gi == M - 1) rhs_val += phi(xcoord(M), y) / hx2;
                if (gj == 1) rhs_val += phi(x, ycoord(0)) / hy2;
                if (gj == N - 1) rhs_val += phi(x, ycoord(N)) / hy2;

                rhs[k] = rhs_val;
                diag[k] = 2.0 / hx2 + 2.0 / hy2 + q;
            }
        }
    }

    void exchange_halo(std::vector<double>& v, double& time_comm) {
        const auto t_start = Clock::now();
        MPI_Request reqs[8];
        int nreq = 0;

        if (left != MPI_PROC_NULL)
            MPI_Irecv(recv_x_left.data(), local_ny, MPI_DOUBLE, left, 10, comm, &reqs[nreq++]);
        if (right != MPI_PROC_NULL)
            MPI_Irecv(recv_x_right.data(), local_ny, MPI_DOUBLE, right, 11, comm, &reqs[nreq++]);
        if (down != MPI_PROC_NULL)
            MPI_Irecv(&v[id(1, 0)], local_nx, MPI_DOUBLE, down, 20, comm, &reqs[nreq++]);
        if (up != MPI_PROC_NULL)
            MPI_Irecv(&v[id(1, local_ny + 1)], local_nx, MPI_DOUBLE, up, 21, comm, &reqs[nreq++]);

        if (left != MPI_PROC_NULL) {
            for (int j = 1; j <= local_ny; ++j) send_x_left[j - 1] = v[id(1, j)];
            MPI_Isend(send_x_left.data(), local_ny, MPI_DOUBLE, left, 11, comm, &reqs[nreq++]);
        }
        if (right != MPI_PROC_NULL) {
            for (int j = 1; j <= local_ny; ++j) send_x_right[j - 1] = v[id(local_nx, j)];
            MPI_Isend(send_x_right.data(), local_ny, MPI_DOUBLE, right, 10, comm, &reqs[nreq++]);
        }
        if (down != MPI_PROC_NULL)
            MPI_Isend(&v[id(1, 1)], local_nx, MPI_DOUBLE, down, 21, comm, &reqs[nreq++]);
        if (up != MPI_PROC_NULL)
            MPI_Isend(&v[id(1, local_ny)], local_nx, MPI_DOUBLE, up, 20, comm, &reqs[nreq++]);

        if (nreq > 0)
            MPI_Waitall(nreq, reqs, MPI_STATUSES_IGNORE);

        if (left != MPI_PROC_NULL)
            for (int j = 1; j <= local_ny; ++j) v[id(0, j)] = recv_x_left[j - 1];
        if (right != MPI_PROC_NULL)
            for (int j = 1; j <= local_ny; ++j) v[id(local_nx + 1, j)] = recv_x_right[j - 1];

        time_comm += elapsed_seconds(t_start, Clock::now());
    }

    void apply_A(std::vector<double>& v, std::vector<double>& out,
                 double& time_compute, double& time_comm) {
        exchange_halo(v, time_comm);

        const auto t_c = Clock::now();
        const double hx2 = hx * hx;
        const double hy2 = hy * hy;
        PRAGMA_OMP(omp parallel for collapse(2) schedule(static))
        for (int j = 1; j <= local_ny; ++j) {
            for (int i = 1; i <= local_nx; ++i) {
                const int gi = first_i + i - 1;
                const int gj = first_j + j - 1;
                const std::size_t k = id(i, j);
                double value = diag[k] * v[k];
                if (gi > 1) value -= v[id(i - 1, j)] / hx2;
                if (gi < M - 1) value -= v[id(i + 1, j)] / hx2;
                if (gj > 1) value -= v[id(i, j - 1)] / hy2;
                if (gj < N - 1) value -= v[id(i, j + 1)] / hy2;
                out[k] = value;
            }
        }
        time_compute += elapsed_seconds(t_c, Clock::now());
    }

    void reduce_pair(double local_a, double local_b, double& global_a, double& global_b,
                     double& time_comm) const {
        const auto t_start = Clock::now();
        double local_values[2] = {local_a, local_b};
        double global_values[2] = {0.0, 0.0};
        MPI_Allreduce(local_values, global_values, 2, MPI_DOUBLE, MPI_SUM, comm);
        global_a = global_values[0];
        global_b = global_values[1];
        time_comm += elapsed_seconds(t_start, Clock::now());
    }

    double dot(const std::vector<double>& a, const std::vector<double>& b,
               double& time_compute, double& time_comm) const {
        const auto t_c = Clock::now();
        double local_sum = 0.0;
        PRAGMA_OMP(omp parallel for collapse(2) reduction(+: local_sum) schedule(static))
        for (int j = 1; j <= local_ny; ++j)
            for (int i = 1; i <= local_nx; ++i)
                local_sum += a[id(i, j)] * b[id(i, j)];
        time_compute += elapsed_seconds(t_c, Clock::now());

        const auto t_m = Clock::now();
        double global_sum = 0.0;
        MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
        time_comm += elapsed_seconds(t_m, Clock::now());
        return global_sum;
    }

    double functional(const std::vector<double>& w, const std::vector<double>& residual,
                      double& time_compute, double& time_comm) const {
        const auto t_c = Clock::now();
        double local_sum = 0.0;
        PRAGMA_OMP(omp parallel for collapse(2) reduction(+: local_sum) schedule(static))
        for (int j = 1; j <= local_ny; ++j)
            for (int i = 1; i <= local_nx; ++i) {
                const std::size_t k = id(i, j);
                local_sum += (rhs[k] + residual[k]) * w[k];
            }
        time_compute += elapsed_seconds(t_c, Clock::now());

        const auto t_m = Clock::now();
        double global_sum = 0.0;
        MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, comm);
        time_comm += elapsed_seconds(t_m, Clock::now());
        return -0.5 * global_sum;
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

#ifdef _OPENMP
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
#else
    MPI_Init(&argc, &argv);
#endif

    int rank = 0;
    int processes = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    int M = 80;
    int N = 80;
    std::string output = "solution_mpi.csv";
    if (argc > 1) M = std::atoi(argv[1]);
    if (argc > 2) N = std::atoi(argv[2]);
    if (argc > 3) output = argv[3];
    long long max_iters = -1;
    if (argc > 4) max_iters = std::atoll(argv[4]);

    if (M < 2 || N < 2) {
        if (rank == 0) std::cerr << "Usage: mpiexec -np P ./solver_mpi M N [output.csv|none] [max_iters]\n";
        MPI_Finalize();
        return 1;
    }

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

    LocalSolver solver(M, N, cart, process_grid.px, process_grid.py, coords[1], coords[0]);
    const double local_init = elapsed_seconds(t_init_start, Clock::now());

    int iterations = 0;
    int restarts = 0;
    bool converged = false;
    double local_compute = 0.0;
    double local_comm = 0.0;

    solver.solve(1.0e-8, iterations, restarts, converged, max_iters, local_compute, local_comm);

    const double final_functional = solver.final_functional(local_compute, local_comm);
    const double residual = solver.residual_norm(local_compute, local_comm);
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

    double time_init = 0.0, time_compute = 0.0, time_comm = 0.0, time_finalize = 0.0, time_total = 0.0;
    MPI_Reduce(&local_init, &time_init, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_compute, &time_compute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_comm, &time_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_finalize, &time_finalize, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_total, &time_total, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
#ifdef _OPENMP
        std::cout << "Variant 19, MPI+OpenMP\n";
        std::cout << "OpenMP threads per process: " << omp_get_max_threads() << "\n";
#else
        std::cout << "Variant 19, MPI\n";
#endif
        std::cout << "Grid: " << M << " x " << N << "\n";
        std::cout << "Processes: " << processes << "\n";
        std::cout << "Process grid: " << process_grid.px << " x " << process_grid.py << "\n";
        std::cout << "Iterations: " << iterations << "\n";
        std::cout << "Restarts due to functional growth: " << restarts << "\n";
        std::cout << std::setprecision(12);
        std::cout << "Final functional J: " << final_functional << "\n";
        std::cout << "Converged by criterion (16): " << (converged ? "yes" : "no") << "\n";
        std::cout << "Residual norm: " << residual << "\n";
        std::cout << "Time total (seconds): " << time_total << "\n";
        std::cout << "Time init (seconds): " << time_init << "\n";
        std::cout << "Time compute loops (seconds): " << time_compute << "\n";
        std::cout << "Time comm (seconds): " << time_comm << "\n";
        std::cout << "Time H2D/D2H (seconds): 0\n";
        std::cout << "Time finalize (seconds): " << time_finalize << "\n";
        std::cout << "Output file: " << output << "\n";
        if (!file_ok) std::cerr << "Cannot write output file: " << output << "\n";
    }

    MPI_Finalize();
    return file_ok ? 0 : 3;
}