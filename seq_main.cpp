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

class SequentialSolver {
public:
    SequentialSolver(int M_, int N_)
        : M(M_), N(N_),
          nx(M_ - 1), ny(N_ - 1),
          stride(static_cast<std::size_t>(nx) + 2),
          total_size(stride * (static_cast<std::size_t>(ny) + 2)),
          hx(4.0 / M_), hy(4.0 / N_), cell_area(hx * hy),
          eps(std::max(hx, hy) * std::max(hx, hy)),
          q_fictitious(1.0 / (eps * eps)),
          rhs(total_size, 0.0),
          diag(total_size, 0.0),
          u(total_size, 0.0),
          r(total_size, 0.0),
          z(total_size, 0.0),
          p(total_size, 0.0),
          Ap(total_size, 0.0) {
        build_system();
    }

    void solve(double delta, int& iterations, int& restarts, bool& converged,
               long long max_iters_limit, double& time_compute) {
        const long long default_max = static_cast<long long>(nx) * ny;
        const long long max_iterations =
            (max_iters_limit > 0) ? std::min(default_max, max_iters_limit) : default_max;
        const int max_restarts = 10;
        iterations = 0;
        restarts = 0;
        converged = false;

        const auto t_compute_start = Clock::now();

        apply_A(u, Ap);
        for (int j = 1; j <= ny; ++j) {
            for (int i = 1; i <= nx; ++i) {
                const std::size_t k = id(i, j);
                r[k] = rhs[k] - Ap[k];
                z[k] = r[k] / diag[k];
                p[k] = z[k];
            }
        }

        double rz = 0.0;
        double previous_functional = 0.0;
        for (int j = 1; j <= ny; ++j) {
            for (int i = 1; i <= nx; ++i) {
                const std::size_t k = id(i, j);
                rz += r[k] * z[k];
                previous_functional += (rhs[k] + r[k]) * u[k];
            }
        }
        previous_functional *= -0.5;

        while (iterations < max_iterations) {
            apply_A(p, Ap);
            double denominator = 0.0;
            double p_norm = 0.0;
            for (int j = 1; j <= ny; ++j) {
                for (int i = 1; i <= nx; ++i) {
                    const std::size_t k = id(i, j);
                    denominator += p[k] * Ap[k];
                    p_norm += p[k] * p[k];
                }
            }

            if (std::fabs(denominator) < 1.0e-30 || std::fabs(rz) < 1.0e-30) {
                converged = true;
                break;
            }

            const double alpha = rz / denominator;
            const double change_norm = std::fabs(alpha) * std::sqrt(cell_area * p_norm);

            double current_functional = 0.0;
            double rz_new = 0.0;
            for (int j = 1; j <= ny; ++j) {
                for (int i = 1; i <= nx; ++i) {
                    const std::size_t k = id(i, j);
                    u[k] += alpha * p[k];
                    r[k] -= alpha * Ap[k];
                    z[k] = r[k] / diag[k];
                    current_functional += (rhs[k] + r[k]) * u[k];
                    rz_new += r[k] * z[k];
                }
            }
            current_functional *= -0.5;

            const double functional_tolerance =
                1.0e-12 * std::max(1.0, std::fabs(previous_functional));

            if (current_functional > previous_functional + functional_tolerance) {
                for (int j = 1; j <= ny; ++j) {
                    for (int i = 1; i <= nx; ++i) {
                        const std::size_t k = id(i, j);
                        u[k] -= alpha * p[k];
                    }
                }
                apply_A(u, Ap);
                rz = 0.0;
                previous_functional = 0.0;
                for (int j = 1; j <= ny; ++j) {
                    for (int i = 1; i <= nx; ++i) {
                        const std::size_t k = id(i, j);
                        r[k] = rhs[k] - Ap[k];
                        z[k] = r[k] / diag[k];
                        p[k] = z[k];
                        rz += r[k] * z[k];
                        previous_functional += (rhs[k] + r[k]) * u[k];
                    }
                }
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
            for (int j = 1; j <= ny; ++j) {
                for (int i = 1; i <= nx; ++i) {
                    const std::size_t k = id(i, j);
                    p[k] = z[k] + beta * p[k];
                }
            }
            rz = rz_new;
        }

        time_compute += elapsed_seconds(t_compute_start, Clock::now());
    }

    double residual_norm(double& time_compute) const {
        const auto t_start = Clock::now();
        double sum = 0.0;
        for (int j = 1; j <= ny; ++j) {
            for (int i = 1; i <= nx; ++i) {
                const std::size_t k = id(i, j);
                sum += r[k] * r[k];
            }
        }
        const double res = std::sqrt(sum);
        time_compute += elapsed_seconds(t_start, Clock::now());
        return res;
    }

    double final_functional(double& time_compute) const {
        const auto t_start = Clock::now();
        double sum = 0.0;
        for (int j = 1; j <= ny; ++j) {
            for (int i = 1; i <= nx; ++i) {
                const std::size_t k = id(i, j);
                sum += (rhs[k] + r[k]) * u[k];
            }
        }
        time_compute += elapsed_seconds(t_start, Clock::now());
        return -0.5 * sum;
    }

    bool write_solution(const std::string& filename) const {
        std::ofstream out(filename.c_str());
        if (!out) return false;
        out << "x,y,u\n" << std::setprecision(17);
        for (int j = 0; j <= N; ++j) {
            for (int i = 0; i <= M; ++i) {
                const double x = -2.0 + 4.0 * i / M;
                const double y = -2.0 + 4.0 * j / N;
                const double value = (i == 0 || i == M || j == 0 || j == N)
                    ? phi(x, y)
                    : u[id(i, j)];
                out << x << ',' << y << ',' << value << '\n';
            }
        }
        return true;
    }

    void release() {
        std::vector<double>().swap(rhs);
        std::vector<double>().swap(diag);
        std::vector<double>().swap(u);
        std::vector<double>().swap(r);
        std::vector<double>().swap(z);
        std::vector<double>().swap(p);
        std::vector<double>().swap(Ap);
    }

private:
    int M, N, nx, ny;
    std::size_t stride, total_size;
    double hx, hy, cell_area, eps, q_fictitious;
    std::vector<double> rhs, diag, u, r, z, p, Ap;

    std::size_t id(int i, int j) const {
        return static_cast<std::size_t>(j) * stride + static_cast<std::size_t>(i);
    }
    double xcoord(int i) const { return -2.0 + i * hx; }
    double ycoord(int j) const { return -2.0 + j * hy; }

    void build_system() {
        const double hx2 = hx * hx;
        const double hy2 = hy * hy;
        for (int j = 1; j <= ny; ++j) {
            const double y = ycoord(j);
            const double yl = y - 0.5 * hy;
            const double yr = y + 0.5 * hy;
            for (int i = 1; i <= nx; ++i) {
                const double x = xcoord(i);
                const double xl = x - 0.5 * hx;
                const double xr = x + 0.5 * hx;
                const std::size_t k = id(i, j);

                const double area_fict = fictitious_area(xl, xr, yl, yr);
                const double fict_fraction = area_fict / cell_area;
                const double domain_fraction = 1.0 - fict_fraction;
                const double q = fict_fraction * q_fictitious;
                double rhs_val = domain_fraction + q * phi(x, y);

                if (i == 1) rhs_val += phi(xcoord(0), y) / hx2;
                if (i == nx) rhs_val += phi(xcoord(M), y) / hx2;
                if (j == 1) rhs_val += phi(x, ycoord(0)) / hy2;
                if (j == ny) rhs_val += phi(x, ycoord(N)) / hy2;

                rhs[k] = rhs_val;
                diag[k] = 2.0 / hx2 + 2.0 / hy2 + q;
            }
        }
    }

    void apply_A(const std::vector<double>& v, std::vector<double>& out) const {
        const double hx2 = hx * hx;
        const double hy2 = hy * hy;
        for (int j = 1; j <= ny; ++j) {
            for (int i = 1; i <= nx; ++i) {
                const std::size_t k = id(i, j);
                double value = diag[k] * v[k];
                if (i > 1) value -= v[id(i - 1, j)] / hx2;
                if (i < nx) value -= v[id(i + 1, j)] / hx2;
                if (j > 1) value -= v[id(i, j - 1)] / hy2;
                if (j < ny) value -= v[id(i, j + 1)] / hy2;
                out[k] = value;
            }
        }
    }
};

int main(int argc, char** argv) {
    int M = 80;
    int N = 80;
    std::string output = "solution_seq.csv";
    long long max_iters = -1;
    if (argc > 1) M = std::atoi(argv[1]);
    if (argc > 2) N = std::atoi(argv[2]);
    if (argc > 3) output = argv[3];
    if (argc > 4) max_iters = std::atoll(argv[4]);

    if (M < 2 || N < 2) {
        std::cerr << "Usage: ./solver_seq M N [output.csv|none] [max_iters]\n";
        return 1;
    }

    const auto t_total_start = Clock::now();

    const auto t_init_start = Clock::now();
    SequentialSolver solver(M, N);
    const double time_init = elapsed_seconds(t_init_start, Clock::now());

    int iterations = 0;
    int restarts = 0;
    bool converged = false;
    double time_compute = 0.0;

    solver.solve(1.0e-8, iterations, restarts, converged, max_iters, time_compute);

    const double final_J = solver.final_functional(time_compute);
    const double residual = solver.residual_norm(time_compute);

    bool file_ok = true;
    if (output != "none") {
        file_ok = solver.write_solution(output);
    }

    const auto t_fin_start = Clock::now();
    solver.release();
    const double time_finalize = elapsed_seconds(t_fin_start, Clock::now());

    const double time_total = elapsed_seconds(t_total_start, Clock::now());

    std::cout << "Variant 19, Sequential\n";
    std::cout << "Grid: " << M << " x " << N << "\n";
    std::cout << "Iterations: " << iterations << "\n";
    std::cout << "Restarts due to functional growth: " << restarts << "\n";
    std::cout << std::setprecision(12);
    std::cout << "Final functional J: " << final_J << "\n";
    std::cout << "Converged by criterion (16): " << (converged ? "yes" : "no") << "\n";
    std::cout << "Residual norm: " << residual << "\n";
    std::cout << "Time total (seconds): " << time_total << "\n";
    std::cout << "Time init (seconds): " << time_init << "\n";
    std::cout << "Time compute loops (seconds): " << time_compute << "\n";
    std::cout << "Time comm (seconds): 0\n";
    std::cout << "Time H2D/D2H (seconds): 0\n";
    std::cout << "Time finalize (seconds): " << time_finalize << "\n";
    std::cout << "Output file: " << output << "\n";
    if (!file_ok) std::cerr << "Cannot write output file: " << output << "\n";

    return file_ok ? 0 : 3;
}