#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Matrix = std::vector<std::vector<double>>;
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

}  // namespace

std::vector<double> f(const Matrix& X) {
    const double A = 10.0;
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

class GA_m {
public:
    GA_m(int pop_size,
         Matrix bounds,
         Objective objective,
         double crossover_rate = 0.9,
         double mutation_rate = -1.0,
         int generations = 100,
         int tournament_k = 3,
         int elite_k = 2,
         double eta_c = 20.0,
         double eta_m = 20.0,
         std::uint64_t seed = 1,
         std::optional<int> restart_patience = 1000)
        : pop_size_(pop_size),
          bounds_(std::move(bounds)),
          f_(std::move(objective)),
          crossover_rate_(crossover_rate),
          generations_(generations),
          tournament_k_(tournament_k),
          elite_k_(elite_k),
          eta_c_(eta_c),
          eta_m_(eta_m),
          restart_patience_(restart_patience),
          rng_(seed) {
        validate_and_initialize(mutation_rate);
    }

    GA_m(int pop_size,
         Matrix bounds,
         std::vector<double> precision,
         Objective objective,
         double crossover_rate = 0.9,
         double mutation_rate = -1.0,
         int generations = 100,
         int tournament_k = 3,
         int elite_k = 2,
         double eta_c = 20.0,
         double eta_m = 20.0,
         std::uint64_t seed = 1,
         std::optional<int> restart_patience = 1000)
        : GA_m(pop_size,
               std::move(bounds),
               std::move(objective),
               crossover_rate,
               mutation_rate,
               generations,
               tournament_k,
               elite_k,
               eta_c,
               eta_m,
               seed,
               restart_patience) {
        precision_ = std::move(precision);  // 实数编码不使用 precision，仅保留旧接口兼容
    }

    std::pair<std::vector<double>, double> run(bool verbose = true) {
        auto evaluated = evaluate(pop_);
        Matrix X = std::move(evaluated.first);
        std::vector<double> fit = std::move(evaluated.second);

        std::size_t best_i = argmin(fit);
        best_fit_ = fit[best_i];
        best_x_ = X[best_i];
        int count = 0;

        for (int gen = 0; gen < generations_; ++gen) {
            const auto sorted = argsort(fit);
            const int elite_count = std::min(elite_k_, pop_size_);
            Matrix elites(static_cast<std::size_t>(elite_count));
            for (int i = 0; i < elite_count; ++i) {
                elites[static_cast<std::size_t>(i)] = pop_[sorted[static_cast<std::size_t>(i)]];
            }

            Matrix parents = selection(fit);
            Matrix children = sbx_crossover(parents);
            children = polynomial_mutation(children);

            for (int i = 0; i < elite_count; ++i) {
                children[static_cast<std::size_t>(i)] = elites[static_cast<std::size_t>(i)];
            }
            pop_ = clip_population(std::move(children));

            evaluated = evaluate(pop_);
            X = std::move(evaluated.first);
            fit = std::move(evaluated.second);
            best_i = argmin(fit);

            if (fit[best_i] < best_fit_) {
                best_fit_ = fit[best_i];
                best_x_ = X[best_i];
                count = 0;
            } else {
                ++count;
            }

            if (restart_patience_.has_value() && count >= restart_patience_.value()) {
                std::cout << "在第 " << (gen + 1) << " 代触发重启\n";
                const int num = std::max(1, pop_size_ / 2);
                const auto worst_sorted = argsort(fit);
                for (int n = 0; n < num; ++n) {
                    const std::size_t idx = worst_sorted[worst_sorted.size() - num + n];
                    pop_[idx] = random_individual();
                }

                evaluated = evaluate(pop_);
                X = std::move(evaluated.first);
                fit = std::move(evaluated.second);
                best_i = argmin(fit);
                if (fit[best_i] < best_fit_) {
                    best_fit_ = fit[best_i];
                    best_x_ = X[best_i];
                }
                count = 0;
            }

            const int interval = std::max(1, generations_ / 10);
            if (verbose && (gen + 1) % interval == 0) {
                std::cout << "第 " << std::setw(4) << (gen + 1)
                          << "代种群 | best_fit=" << format_g(best_fit_) << "\n";
            }
        }

        return {best_x_, best_fit_};
    }

private:
    void validate_and_initialize(double mutation_rate) {
        if (pop_size_ <= 0) {
            throw std::invalid_argument("pop_size 必须 > 0");
        }
        if (generations_ < 0) {
            throw std::invalid_argument("generations 必须 >= 0");
        }
        if (tournament_k_ <= 0) {
            throw std::invalid_argument("tournament_k 必须 > 0");
        }
        if (elite_k_ < 0 || elite_k_ > pop_size_) {
            throw std::invalid_argument("elite_k 必须在 [0, pop_size] 内");
        }
        if (!std::isfinite(crossover_rate_) || crossover_rate_ < 0.0 || crossover_rate_ > 1.0) {
            throw std::invalid_argument("crossover_rate 必须在 [0,1] 内");
        }
        if (!std::isfinite(eta_c_) || !std::isfinite(eta_m_) || eta_c_ <= 0.0 ||
            eta_m_ <= 0.0) {
            throw std::invalid_argument("eta_c 和 eta_m 必须 > 0");
        }
        if (restart_patience_.has_value() && restart_patience_.value() <= 0) {
            throw std::invalid_argument("restart_patience 必须 > 0，或使用 std::nullopt 关闭重启");
        }
        if (bounds_.empty()) {
            throw std::invalid_argument("bounds 至少需要包含 1 个维度");
        }
        for (const auto& row : bounds_) {
            if (row.size() != 2) {
                throw std::invalid_argument("bounds 形状必须是 (D,2)");
            }
            if (!std::isfinite(row[0]) || !std::isfinite(row[1])) {
                throw std::invalid_argument("bounds 必须是有限数");
            }
            if (row[1] <= row[0]) {
                throw std::invalid_argument("每维上界必须大于下界");
            }
        }

        D_ = bounds_.size();
        low_.resize(D_);
        high_.resize(D_);
        for (std::size_t j = 0; j < D_; ++j) {
            low_[j] = bounds_[j][0];
            high_[j] = bounds_[j][1];
        }

        mutation_rate_ = mutation_rate < 0.0 ? 1.0 / static_cast<double>(D_) : mutation_rate;
        if (!std::isfinite(mutation_rate_) || mutation_rate_ < 0.0 || mutation_rate_ > 1.0) {
            throw std::invalid_argument("mutation_rate 必须在 [0,1] 内，或传负数使用默认 1/D");
        }

        pop_.assign(static_cast<std::size_t>(pop_size_), std::vector<double>(D_, 0.0));
        for (auto& individual : pop_) {
            individual = random_individual();
        }

        best_fit_ = std::numeric_limits<double>::infinity();
    }

    std::vector<double> random_individual() {
        std::vector<double> x(D_, 0.0);
        for (std::size_t j = 0; j < D_; ++j) {
            std::uniform_real_distribution<double> dist(low_[j], high_[j]);
            x[j] = dist(rng_);
        }
        return x;
    }

    Matrix clip_population(Matrix pop) const {
        for (auto& individual : pop) {
            for (std::size_t j = 0; j < D_; ++j) {
                individual[j] = clip_value(individual[j], low_[j], high_[j]);
            }
        }
        return pop;
    }

    std::pair<Matrix, std::vector<double>> evaluate(const Matrix& pop) const {
        Matrix X = pop;
        for (auto& individual : X) {
            if (individual.size() != D_) {
                throw std::invalid_argument("种群个体维度与 bounds 不匹配");
            }
            for (std::size_t j = 0; j < D_; ++j) {
                individual[j] = clip_value(individual[j], low_[j], high_[j]);
            }
        }

        std::vector<double> fit = f_(X);
        if (fit.size() != X.size()) {
            throw std::invalid_argument("目标函数 f 必须返回长度为 N 的适应度数组");
        }
        return {X, fit};
    }

    std::size_t tournament_select(const std::vector<double>& fit) {
        std::uniform_int_distribution<int> idx_dist(0, pop_size_ - 1);
        std::size_t best_idx = static_cast<std::size_t>(idx_dist(rng_));
        for (int i = 1; i < tournament_k_; ++i) {
            const std::size_t idx = static_cast<std::size_t>(idx_dist(rng_));
            if (fit[idx] < fit[best_idx]) {
                best_idx = idx;
            }
        }
        return best_idx;
    }

    Matrix selection(const std::vector<double>& fit) {
        Matrix parents = pop_;
        for (int i = 0; i < pop_size_; ++i) {
            parents[static_cast<std::size_t>(i)] = pop_[tournament_select(fit)];
        }
        return parents;
    }

    Matrix sbx_crossover(const Matrix& parents) {
        Matrix offspring = parents;
        std::uniform_real_distribution<double> real_dist(0.0, 1.0);
        constexpr double eps = 1e-14;

        for (int i = 0; i < pop_size_ - 1; i += 2) {
            if (real_dist(rng_) >= crossover_rate_) {
                continue;
            }

            const auto& p1 = parents[static_cast<std::size_t>(i)];
            const auto& p2 = parents[static_cast<std::size_t>(i + 1)];
            auto c1 = p1;
            auto c2 = p2;

            for (std::size_t j = 0; j < D_; ++j) {
                if (real_dist(rng_) > 0.5 || std::abs(p1[j] - p2[j]) <= eps) {
                    continue;
                }

                const double x1 = std::min(p1[j], p2[j]);
                const double x2 = std::max(p1[j], p2[j]);
                const double yl = low_[j];
                const double yu = high_[j];
                const double rand = real_dist(rng_);

                double beta = 1.0 + 2.0 * (x1 - yl) / (x2 - x1);
                double alpha = 2.0 - std::pow(beta, -(eta_c_ + 1.0));
                double betaq = 0.0;
                if (rand <= 1.0 / alpha) {
                    betaq = std::pow(rand * alpha, 1.0 / (eta_c_ + 1.0));
                } else {
                    betaq = std::pow(1.0 / (2.0 - rand * alpha), 1.0 / (eta_c_ + 1.0));
                }
                double child1 = 0.5 * ((x1 + x2) - betaq * (x2 - x1));

                beta = 1.0 + 2.0 * (yu - x2) / (x2 - x1);
                alpha = 2.0 - std::pow(beta, -(eta_c_ + 1.0));
                if (rand <= 1.0 / alpha) {
                    betaq = std::pow(rand * alpha, 1.0 / (eta_c_ + 1.0));
                } else {
                    betaq = std::pow(1.0 / (2.0 - rand * alpha), 1.0 / (eta_c_ + 1.0));
                }
                double child2 = 0.5 * ((x1 + x2) + betaq * (x2 - x1));

                child1 = clip_value(child1, yl, yu);
                child2 = clip_value(child2, yl, yu);

                if (real_dist(rng_) < 0.5) {
                    c1[j] = child2;
                    c2[j] = child1;
                } else {
                    c1[j] = child1;
                    c2[j] = child2;
                }
            }

            offspring[static_cast<std::size_t>(i)] = std::move(c1);
            offspring[static_cast<std::size_t>(i + 1)] = std::move(c2);
        }

        return offspring;
    }

    Matrix polynomial_mutation(const Matrix& pop) {
        Matrix out = pop;
        std::uniform_real_distribution<double> real_dist(0.0, 1.0);
        const double mut_pow = 1.0 / (eta_m_ + 1.0);

        for (auto& individual : out) {
            for (std::size_t j = 0; j < D_; ++j) {
                if (real_dist(rng_) >= mutation_rate_) {
                    continue;
                }

                const double xl = low_[j];
                const double xu = high_[j];
                const double span = xu - xl;
                if (span <= 0.0) {
                    continue;
                }

                const double x = clip_value(individual[j], xl, xu);
                const double delta1 = (x - xl) / span;
                const double delta2 = (xu - x) / span;
                const double rand = real_dist(rng_);
                double deltaq = 0.0;

                if (rand < 0.5) {
                    const double xy = 1.0 - delta1;
                    const double val =
                        2.0 * rand + (1.0 - 2.0 * rand) * std::pow(xy, eta_m_ + 1.0);
                    deltaq = std::pow(val, mut_pow) - 1.0;
                } else {
                    const double xy = 1.0 - delta2;
                    const double val = 2.0 * (1.0 - rand) +
                                       2.0 * (rand - 0.5) * std::pow(xy, eta_m_ + 1.0);
                    deltaq = 1.0 - std::pow(val, mut_pow);
                }

                individual[j] = clip_value(x + deltaq * span, xl, xu);
            }
        }

        return out;
    }

    int pop_size_;
    Matrix bounds_;
    std::vector<double> precision_;
    Objective f_;
    double crossover_rate_;
    double mutation_rate_ = 0.0;
    int generations_;
    int tournament_k_;
    int elite_k_;
    double eta_c_;
    double eta_m_;
    std::optional<int> restart_patience_;
    std::mt19937_64 rng_;

    std::size_t D_ = 0;
    std::vector<double> low_;
    std::vector<double> high_;
    Matrix pop_;

    std::vector<double> best_x_;
    double best_fit_;
};

int main() {
    const int D = 10;
    Matrix bounds(static_cast<std::size_t>(D), std::vector<double>{-5.12, 5.12});

    GA_m ga(
        200,
        bounds,
        f,
        0.9,
        -1.0,
        10000,
        3,
        4,
        20.0,
        20.0,
        1,
        1000
    );

    auto [best_X, best_fit] = ga.run(true);
    std::cout << std::setprecision(17) << "best_fit: " << best_fit << "\n";
    std::cout << "best_X: " << format_vector(best_X) << "\n";

    return 0;
}
