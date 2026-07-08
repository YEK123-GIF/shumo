#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Matrix = std::vector<std::vector<double>>;
using Front = std::vector<std::size_t>;
using Fronts = std::vector<Front>;
using Objective = std::function<Matrix(const Matrix&)>;

namespace {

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

std::string format_matrix_head(const Matrix& values, std::size_t max_rows = 10) {
    std::ostringstream oss;
    const std::size_t rows = std::min(values.size(), max_rows);
    for (std::size_t i = 0; i < rows; ++i) {
        oss << format_vector(values[i]);
        if (i + 1 < rows) {
            oss << "\n";
        }
    }
    return oss.str();
}

bool dominates(const std::vector<double>& a, const std::vector<double>& b) {
    bool strictly_better = false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] > b[i]) {
            return false;
        }
        if (a[i] < b[i]) {
            strictly_better = true;
        }
    }
    return strictly_better;
}

}  // namespace

Matrix f(const Matrix& X) {
    Matrix result(X.size(), std::vector<double>(2, 0.0));
    const std::size_t D = X.empty() ? 0 : X[0].size();

    for (std::size_t i = 0; i < X.size(); ++i) {
        const double f1 = X[i][0];
        double g = 1.0;
        if (D > 1) {
            double sum = 0.0;
            for (std::size_t j = 1; j < D; ++j) {
                sum += X[i][j];
            }
            g += 9.0 * sum / static_cast<double>(D - 1);
        }

        const double ratio = std::max(0.0, f1 / g);
        const double f2 = g * (1.0 - std::sqrt(ratio));
        result[i] = {f1, f2};
    }

    return result;
}

class NSGA2 {
public:
    NSGA2(int pop_size,
          Matrix bounds,
          Objective objective,
          double crossover_rate = 0.9,
          double mutation_rate = -1.0,
          int generations = 100,
          int tournament_k = 2,
          double eta_c = 20.0,
          double eta_m = 20.0,
          std::uint64_t seed = 1)
        : pop_size_(pop_size),
          bounds_(std::move(bounds)),
          f_(std::move(objective)),
          crossover_rate_(crossover_rate),
          generations_(generations),
          tournament_k_(tournament_k),
          eta_c_(eta_c),
          eta_m_(eta_m),
          rng_(seed) {
        validate_and_initialize(mutation_rate);
    }

    NSGA2(int pop_size,
          Matrix bounds,
          std::vector<double> precision,
          Objective objective,
          double crossover_rate = 0.9,
          double mutation_rate = -1.0,
          int generations = 100,
          int tournament_k = 2,
          double eta_c = 20.0,
          double eta_m = 20.0,
          std::uint64_t seed = 1)
        : NSGA2(pop_size,
                std::move(bounds),
                std::move(objective),
                crossover_rate,
                mutation_rate,
                generations,
                tournament_k,
                eta_c,
                eta_m,
                seed) {
        precision_ = std::move(precision);  // 实数编码不使用 precision，仅保留接口风格
    }

    std::pair<Matrix, Matrix> run(bool verbose = true) {
        auto evaluated = evaluate(pop_);
        Matrix X = std::move(evaluated.first);
        Matrix F = std::move(evaluated.second);
        pop_ = X;

        auto assigned = assign_rank_and_crowding(F);
        Fronts fronts = std::move(assigned.fronts);
        std::vector<int> rank = std::move(assigned.rank);
        std::vector<double> crowding = std::move(assigned.crowding);
        update_best_front(X, F, fronts.front());

        for (int gen = 0; gen < generations_; ++gen) {
            Matrix parents = selection(rank, crowding);
            Matrix children = sbx_crossover(parents);
            children = polynomial_mutation(children);

            auto child_evaluated = evaluate(children);
            Matrix child_X = std::move(child_evaluated.first);
            Matrix child_F = std::move(child_evaluated.second);

            Matrix combined_X = X;
            combined_X.insert(combined_X.end(), child_X.begin(), child_X.end());
            Matrix combined_F = F;
            combined_F.insert(combined_F.end(), child_F.begin(), child_F.end());

            auto selected = environmental_select(combined_X, combined_F);
            X = std::move(selected.first);
            F = std::move(selected.second);
            pop_ = X;

            assigned = assign_rank_and_crowding(F);
            fronts = std::move(assigned.fronts);
            rank = std::move(assigned.rank);
            crowding = std::move(assigned.crowding);
            update_best_front(X, F, fronts.front());

            const int interval = std::max(1, generations_ / 10);
            if (verbose && (gen + 1) % interval == 0) {
                const auto f_min = objective_min(F);
                std::cout << "第 " << std::setw(4) << (gen + 1)
                          << "代种群 | pareto_front=" << fronts.front().size()
                          << " | f_min=" << format_vector_g(f_min) << "\n";
            }
        }

        return {best_front_X_, best_front_F_};
    }

private:
    struct RankCrowding {
        Fronts fronts;
        std::vector<int> rank;
        std::vector<double> crowding;
    };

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
        if (!std::isfinite(crossover_rate_) || crossover_rate_ < 0.0 || crossover_rate_ > 1.0) {
            throw std::invalid_argument("crossover_rate 必须在 [0,1] 内");
        }
        if (!std::isfinite(eta_c_) || !std::isfinite(eta_m_) || eta_c_ <= 0.0 ||
            eta_m_ <= 0.0) {
            throw std::invalid_argument("eta_c 和 eta_m 必须 > 0");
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
    }

    std::vector<double> random_individual() {
        std::vector<double> x(D_, 0.0);
        for (std::size_t j = 0; j < D_; ++j) {
            std::uniform_real_distribution<double> dist(low_[j], high_[j]);
            x[j] = dist(rng_);
        }
        return x;
    }

    std::pair<Matrix, Matrix> evaluate(const Matrix& pop) const {
        Matrix X = pop;
        for (auto& individual : X) {
            if (individual.size() != D_) {
                throw std::invalid_argument("种群个体维度与 bounds 不匹配");
            }
            for (std::size_t j = 0; j < D_; ++j) {
                individual[j] = clip_value(individual[j], low_[j], high_[j]);
            }
        }

        Matrix F = f_(X);
        if (F.size() != X.size()) {
            throw std::invalid_argument("目标函数 f 必须返回形状为 (N,M) 的目标值矩阵");
        }
        if (!F.empty() && F[0].empty()) {
            throw std::invalid_argument("目标函数 f 至少需要返回 1 个目标");
        }

        const std::size_t M = F.empty() ? 0 : F[0].size();
        for (const auto& row : F) {
            if (row.size() != M) {
                throw std::invalid_argument("目标函数 f 返回的每行目标数量必须一致");
            }
            for (double value : row) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument("目标函数 f 返回了非有限目标值");
                }
            }
        }

        return {X, F};
    }

    std::pair<Fronts, std::vector<int>> fast_non_dominated_sort(const Matrix& F) const {
        const std::size_t N = F.size();
        std::vector<Front> dominated_set(N);
        std::vector<int> domination_count(N, 0);
        std::vector<int> rank(N, 0);
        Fronts fronts(1);

        for (std::size_t p = 0; p < N; ++p) {
            for (std::size_t q = 0; q < N; ++q) {
                if (p == q) {
                    continue;
                }

                if (dominates(F[p], F[q])) {
                    dominated_set[p].push_back(q);
                } else if (dominates(F[q], F[p])) {
                    ++domination_count[p];
                }
            }

            if (domination_count[p] == 0) {
                rank[p] = 0;
                fronts[0].push_back(p);
            }
        }

        std::size_t i = 0;
        while (i < fronts.size() && !fronts[i].empty()) {
            Front next_front;
            for (std::size_t p : fronts[i]) {
                for (std::size_t q : dominated_set[p]) {
                    --domination_count[q];
                    if (domination_count[q] == 0) {
                        rank[q] = static_cast<int>(i + 1);
                        next_front.push_back(q);
                    }
                }
            }
            if (!next_front.empty()) {
                fronts.push_back(std::move(next_front));
            }
            ++i;
        }

        return {fronts, rank};
    }

    std::vector<double> crowding_distance(const Matrix& F, const Front& front) const {
        std::vector<double> distance(front.size(), 0.0);
        if (front.empty()) {
            return distance;
        }
        if (front.size() <= 2) {
            std::fill(distance.begin(), distance.end(), std::numeric_limits<double>::infinity());
            return distance;
        }

        const std::size_t M = F[0].size();
        for (std::size_t m = 0; m < M; ++m) {
            std::vector<std::size_t> order(front.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                const double fa = F[front[a]][m];
                const double fb = F[front[b]][m];
                if (fa == fb) {
                    return front[a] < front[b];
                }
                return fa < fb;
            });

            distance[order.front()] = std::numeric_limits<double>::infinity();
            distance[order.back()] = std::numeric_limits<double>::infinity();

            const double f_min = F[front[order.front()]][m];
            const double f_max = F[front[order.back()]][m];
            const double span = f_max - f_min;
            if (span <= 0.0) {
                continue;
            }

            for (std::size_t k = 1; k + 1 < order.size(); ++k) {
                if (std::isinf(distance[order[k]])) {
                    continue;
                }
                const double prev = F[front[order[k - 1]]][m];
                const double next = F[front[order[k + 1]]][m];
                distance[order[k]] += (next - prev) / span;
            }
        }

        return distance;
    }

    RankCrowding assign_rank_and_crowding(const Matrix& F) const {
        auto sorted = fast_non_dominated_sort(F);
        Fronts fronts = std::move(sorted.first);
        std::vector<int> rank = std::move(sorted.second);
        std::vector<double> crowding(F.size(), 0.0);

        for (const auto& front : fronts) {
            const auto distance = crowding_distance(F, front);
            for (std::size_t i = 0; i < front.size(); ++i) {
                crowding[front[i]] = distance[i];
            }
        }

        return {std::move(fronts), std::move(rank), std::move(crowding)};
    }

    std::size_t tournament_select(const std::vector<int>& rank,
                                  const std::vector<double>& crowding) {
        std::uniform_int_distribution<int> idx_dist(0, pop_size_ - 1);
        std::uniform_real_distribution<double> real_dist(0.0, 1.0);
        std::size_t best = static_cast<std::size_t>(idx_dist(rng_));

        for (int i = 1; i < tournament_k_; ++i) {
            const std::size_t candidate = static_cast<std::size_t>(idx_dist(rng_));
            if (rank[candidate] < rank[best]) {
                best = candidate;
            } else if (rank[candidate] == rank[best]) {
                if (crowding[candidate] > crowding[best]) {
                    best = candidate;
                } else if (crowding[candidate] == crowding[best] && real_dist(rng_) < 0.5) {
                    best = candidate;
                }
            }
        }

        return best;
    }

    Matrix selection(const std::vector<int>& rank, const std::vector<double>& crowding) {
        Matrix parents = pop_;
        for (int i = 0; i < pop_size_; ++i) {
            parents[static_cast<std::size_t>(i)] = pop_[tournament_select(rank, crowding)];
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

    std::pair<Matrix, Matrix> environmental_select(const Matrix& X, const Matrix& F) const {
        const auto sorted = fast_non_dominated_sort(F);
        const Fronts& fronts = sorted.first;
        Front selected;
        selected.reserve(static_cast<std::size_t>(pop_size_));

        for (const auto& front : fronts) {
            if (selected.size() + front.size() <= static_cast<std::size_t>(pop_size_)) {
                selected.insert(selected.end(), front.begin(), front.end());
                continue;
            }

            const auto distance = crowding_distance(F, front);
            std::vector<std::size_t> order(front.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
                if (distance[a] == distance[b]) {
                    return front[a] < front[b];
                }
                return distance[a] > distance[b];
            });

            const std::size_t need = static_cast<std::size_t>(pop_size_) - selected.size();
            for (std::size_t i = 0; i < need; ++i) {
                selected.push_back(front[order[i]]);
            }
            break;
        }

        Matrix new_X;
        Matrix new_F;
        new_X.reserve(selected.size());
        new_F.reserve(selected.size());
        for (std::size_t idx : selected) {
            new_X.push_back(X[idx]);
            new_F.push_back(F[idx]);
        }

        return {new_X, new_F};
    }

    void update_best_front(const Matrix& X, const Matrix& F, const Front& front) {
        best_front_X_.clear();
        best_front_F_.clear();
        best_front_X_.reserve(front.size());
        best_front_F_.reserve(front.size());

        for (std::size_t idx : front) {
            best_front_X_.push_back(X[idx]);
            best_front_F_.push_back(F[idx]);
        }
    }

    static std::vector<double> objective_min(const Matrix& F) {
        if (F.empty()) {
            return {};
        }

        std::vector<double> result(F[0].size(), std::numeric_limits<double>::infinity());
        for (const auto& row : F) {
            for (std::size_t j = 0; j < row.size(); ++j) {
                result[j] = std::min(result[j], row[j]);
            }
        }
        return result;
    }

    static std::string format_vector_g(const std::vector<double>& values) {
        std::ostringstream oss;
        oss << "[";
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i != 0) {
                oss << " ";
            }
            oss << format_g(values[i]);
        }
        oss << "]";
        return oss.str();
    }

    int pop_size_;
    Matrix bounds_;
    std::vector<double> precision_;
    Objective f_;
    double crossover_rate_;
    double mutation_rate_ = 0.0;
    int generations_;
    int tournament_k_;
    double eta_c_;
    double eta_m_;
    std::mt19937_64 rng_;

    std::size_t D_ = 0;
    std::vector<double> low_;
    std::vector<double> high_;
    Matrix pop_;

    Matrix best_front_X_;
    Matrix best_front_F_;
};

int main() {
    const int D = 30;
    Matrix bounds(static_cast<std::size_t>(D), std::vector<double>{0.0, 1.0});

    NSGA2 nsga2(
        100,
        bounds,
        f,
        0.9,
        -1.0,
        200,
        2,
        20.0,
        20.0,
        1
    );

    auto [pareto_X, pareto_F] = nsga2.run(true);
    (void)pareto_X;

    std::cout << "pareto_front_size: " << pareto_F.size() << "\n";
    std::cout << "pareto_F 前10个点:\n" << format_matrix_head(pareto_F, 10) << "\n";

    return 0;
}
