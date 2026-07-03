#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Matrix = std::vector<std::vector<double>>;
using Range = std::array<double, 2>;
using Objective = std::function<std::vector<double>(const Matrix&)>;

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;

double clip_value(double x, double low, double high) {
    return std::min(std::max(x, low), high);
}

std::string format_g(double value, int precision = 6) {
    std::ostringstream oss;
    oss << std::setprecision(precision) << std::defaultfloat << value;
    return oss.str();
}

std::string format_vector(const std::vector<double>& values) {
    std::ostringstream oss;
    oss << "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            oss << " ";
        }
        oss << std::setprecision(17) << values[i];
    }
    oss << "]";
    return oss.str();
}

std::vector<std::size_t> argsort(const std::vector<double>& values) {
    std::vector<std::size_t> idx(values.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) {
        if (values[a] == values[b]) {
            return a < b;
        }
        return values[a] < values[b];
    });
    return idx;
}

std::size_t argmin(const std::vector<double>& values) {
    return static_cast<std::size_t>(
        std::distance(values.begin(), std::min_element(values.begin(), values.end())));
}

Matrix expand_range(Range range, int D) {
    return Matrix(static_cast<std::size_t>(D), std::vector<double>{range[0], range[1]});
}

void split_bounds(const Matrix& bounds,
                  int D,
                  std::vector<double>& low,
                  std::vector<double>& high,
                  const std::string& name) {
    if (static_cast<int>(bounds.size()) != D) {
        throw std::invalid_argument(name + " 形状必须是 (D,2)");
    }

    low.assign(static_cast<std::size_t>(D), 0.0);
    high.assign(static_cast<std::size_t>(D), 0.0);
    for (int j = 0; j < D; ++j) {
        if (bounds[static_cast<std::size_t>(j)].size() != 2) {
            throw std::invalid_argument(name + " 形状必须是 (D,2)");
        }
        low[static_cast<std::size_t>(j)] = bounds[static_cast<std::size_t>(j)][0];
        high[static_cast<std::size_t>(j)] = bounds[static_cast<std::size_t>(j)][1];
    }
}

}  // namespace

std::vector<double> rastrigin(const Matrix& X, double A = 10.0) {
    const std::size_t D = X.empty() ? 0 : X[0].size();
    std::vector<double> result(X.size(), A * static_cast<double>(D));

    for (std::size_t i = 0; i < X.size(); ++i) {
        for (std::size_t j = 0; j < D; ++j) {
            const double x = X[i][j];
            result[i] += x * x - A * std::cos(2.0 * PI * x);
        }
    }

    return result;
}

std::vector<double> f(const Matrix& X) {
    return rastrigin(X, 10.0);
}

struct PsoResult {
    std::vector<double> best_x;
    double best_fit;
    std::vector<double> record;
};

PsoResult pso_with_bounds(const Objective& objective,
                          int D,
                          int N,
                          int iters,
                          const Matrix& bounds,
                          const Matrix& vlimit,
                          double c1,
                          double c2,
                          std::uint64_t seed,
                          bool verbose,
                          std::optional<int> restart_patience,
                          double restart_frac) {
    if (D <= 0 || N <= 0 || iters <= 0) {
        throw std::invalid_argument("D、N、iters 必须 > 0");
    }

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> real_dist(0.0, 1.0);

    std::vector<double> low, high, vlow, vhigh;
    split_bounds(bounds, D, low, high, "bounds");
    split_bounds(vlimit, D, vlow, vhigh, "vlimit");

    Matrix x(static_cast<std::size_t>(N), std::vector<double>(static_cast<std::size_t>(D), 0.0));
    Matrix v(static_cast<std::size_t>(N), std::vector<double>(static_cast<std::size_t>(D), 0.0));

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) {
            x[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                low[static_cast<std::size_t>(j)] +
                (high[static_cast<std::size_t>(j)] - low[static_cast<std::size_t>(j)]) *
                    real_dist(rng);
        }
    }

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) {
            v[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                vlow[static_cast<std::size_t>(j)] +
                (vhigh[static_cast<std::size_t>(j)] - vlow[static_cast<std::size_t>(j)]) *
                    real_dist(rng);
        }
    }

    std::vector<double> fx = objective(x);
    Matrix personal_best_x = x;
    std::vector<double> personal_best_fit = fx;

    std::size_t best_idx = argmin(personal_best_fit);
    std::vector<double> group_best_x = personal_best_x[best_idx];
    double group_best_fit = personal_best_fit[best_idx];
    std::vector<double> record(static_cast<std::size_t>(iters), 0.0);
    int count = 0;

    const double w_max = 0.95;
    const double w_min = 0.30;

    for (int it = 0; it < iters; ++it) {
        Matrix r1(static_cast<std::size_t>(N),
                  std::vector<double>(static_cast<std::size_t>(D), 0.0));
        Matrix r2(static_cast<std::size_t>(N),
                  std::vector<double>(static_cast<std::size_t>(D), 0.0));

        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < D; ++j) {
                r1[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = real_dist(rng);
            }
        }
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < D; ++j) {
                r2[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = real_dist(rng);
            }
        }

        const double denom = static_cast<double>(std::max(1, iters - 1));
        const double w = w_max - (w_max - w_min) * (it / denom);

        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < D; ++j) {
                const std::size_t ii = static_cast<std::size_t>(i);
                const std::size_t jj = static_cast<std::size_t>(j);
                v[ii][jj] = w * v[ii][jj] +
                            c1 * r1[ii][jj] * (personal_best_x[ii][jj] - x[ii][jj]) +
                            c2 * r2[ii][jj] * (group_best_x[jj] - x[ii][jj]);
                v[ii][jj] = clip_value(v[ii][jj], vlow[jj], vhigh[jj]);

                x[ii][jj] += v[ii][jj];
                x[ii][jj] = clip_value(x[ii][jj], low[jj], high[jj]);
            }
        }

        std::vector<double> current_fit = objective(x);

        for (int i = 0; i < N; ++i) {
            const std::size_t ii = static_cast<std::size_t>(i);
            if (current_fit[ii] < personal_best_fit[ii]) {
                personal_best_fit[ii] = current_fit[ii];
                personal_best_x[ii] = x[ii];
            }
        }

        best_idx = argmin(personal_best_fit);
        if (personal_best_fit[best_idx] < group_best_fit - 1e-15) {
            group_best_fit = personal_best_fit[best_idx];
            group_best_x = personal_best_x[best_idx];
            count = 0;
        } else {
            ++count;
        }

        if (restart_patience.has_value() && count >= restart_patience.value()) {
            const int num = static_cast<int>(restart_frac * N);
            const auto sorted = argsort(personal_best_fit);

            for (int n = 0; n < num; ++n) {
                const std::size_t idx = sorted[sorted.size() - num + n];
                for (int j = 0; j < D; ++j) {
                    const std::size_t jj = static_cast<std::size_t>(j);
                    x[idx][jj] = low[jj] + (high[jj] - low[jj]) * real_dist(rng);
                }
            }

            for (int n = 0; n < num; ++n) {
                const std::size_t idx = sorted[sorted.size() - num + n];
                for (int j = 0; j < D; ++j) {
                    const std::size_t jj = static_cast<std::size_t>(j);
                    v[idx][jj] = vlow[jj] + (vhigh[jj] - vlow[jj]) * real_dist(rng);
                }
            }

            current_fit = objective(x);
            for (int n = 0; n < num; ++n) {
                const std::size_t idx = sorted[sorted.size() - num + n];
                personal_best_x[idx] = x[idx];
                personal_best_fit[idx] = current_fit[idx];
            }

            best_idx = argmin(personal_best_fit);
            group_best_fit = personal_best_fit[best_idx];
            group_best_x = personal_best_x[best_idx];
            count = 0;

            if (verbose) {
                std::cout << "iter=" << (it + 1)
                          << "时触发重启, best_fit=" << format_g(group_best_fit) << "\n";
            }
        }

        record[static_cast<std::size_t>(it)] = group_best_fit;

        const int interval = std::max(1, iters / 10);
        if (verbose && (it + 1) % interval == 0) {
            std::cout << "iter " << std::setw(5) << (it + 1)
                      << " | best_fit=" << format_g(group_best_fit) << "\n";
        }
    }

    return {group_best_x, group_best_fit, record};
}

PsoResult pso(const Objective& objective,
              int D,
              int N = 100,
              int iters = 10000,
              Range bounds = Range{-5.12, 5.12},
              Range vlimit = Range{-1.0, 1.0},
              double c1 = 0.6,
              double c2 = 0.5,
              std::uint64_t seed = 0,
              bool verbose = true,
              std::optional<int> restart_patience = 1000,
              double restart_frac = 0.5) {
    return pso_with_bounds(objective,
                           D,
                           N,
                           iters,
                           expand_range(bounds, D),
                           expand_range(vlimit, D),
                           c1,
                           c2,
                           seed,
                           verbose,
                           restart_patience,
                           restart_frac);
}

PsoResult pso(const Objective& objective,
              int D,
              int N,
              int iters,
              const Matrix& bounds,
              const Matrix& vlimit,
              double c1 = 0.6,
              double c2 = 0.5,
              std::uint64_t seed = 0,
              bool verbose = true,
              std::optional<int> restart_patience = 1000,
              double restart_frac = 0.5) {
    return pso_with_bounds(objective,
                           D,
                           N,
                           iters,
                           bounds,
                           vlimit,
                           c1,
                           c2,
                           seed,
                           verbose,
                           restart_patience,
                           restart_frac);
}

int main() {
    const int D = 10;
    PsoResult result = pso(
        f,
        D,
        50,
        1000000,
        Range{-5.12, 5.12},
        Range{-0.5, 0.5},
        0.6,
        0.5,
        0,
        true,
        1000,
        0.5
    );

    std::cout << std::setprecision(17) << "best_fit: " << result.best_fit << "\n";
    std::cout << "best_x: " << format_vector(result.best_x) << "\n";

    return 0;
}
