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
using BitMatrix = std::vector<std::vector<std::uint8_t>>;
using Objective = std::function<std::vector<double>(const Matrix&)>;

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;

double clip_value(double x, double low, double high) {
    return std::min(std::max(x, low), high);
}

double round_half_to_even(double x) {
    const double floor_value = std::floor(x);
    const double fraction = x - floor_value;

    if (fraction < 0.5) {
        return floor_value;
    }
    if (fraction > 0.5) {
        return floor_value + 1.0;
    }

    const auto lower = static_cast<std::int64_t>(floor_value);
    return (lower % 2 == 0) ? floor_value : floor_value + 1.0;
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

class GA {
public:
    GA(int pop_size,
       Matrix bounds,
       std::vector<double> precision,
       Objective objective,
       double crossover_rate = 0.7,
       int generations = 100,
       int tournament_k = 3,
       int elite_k = 2,
       std::uint64_t seed = 1)
        : pop_size_(pop_size),
          bounds_(std::move(bounds)),
          precision_(std::move(precision)),
          f_(std::move(objective)),
          crossover_rate_(crossover_rate),
          generations_(generations),
          tournament_k_(tournament_k),
          elite_k_(elite_k),
          rng_(seed) {
        if (pop_size_ <= 0) {
            throw std::invalid_argument("pop_size 必须 > 0");
        }
        for (double p : precision_) {
            if (p <= 0.0) {
                throw std::invalid_argument("precision 必须 > 0");
            }
        }
        if (bounds_.empty()) {
            throw std::invalid_argument("bounds 形状必须是 (D,2)");
        }
        for (const auto& row : bounds_) {
            if (row.size() != 2) {
                throw std::invalid_argument("bounds 形状必须是 (D,2)");
            }
        }

        D_ = bounds_.size();
        if (precision_.size() != D_) {
            throw std::invalid_argument("precision 必须是 (D,)");
        }

        for (const auto& row : bounds_) {
            if (row[1] <= row[0]) {
                throw std::invalid_argument("每维上界必须大于下界");
            }
        }

        Matrix zeros(1, std::vector<double>(D_, 0.0));
        widths_ = encode(zeros, bounds_, precision_).second;
        total_bits_ = std::accumulate(widths_.begin(), widths_.end(), 0);

        std::uniform_int_distribution<int> bit_dist(0, 1);
        pop_.assign(static_cast<std::size_t>(pop_size_),
                    std::vector<std::uint8_t>(static_cast<std::size_t>(total_bits_), 0));
        for (auto& individual : pop_) {
            for (auto& bit : individual) {
                bit = static_cast<std::uint8_t>(bit_dist(rng_));
            }
        }

        best_fit_ = std::numeric_limits<double>::infinity();
    }

    static std::pair<BitMatrix, std::vector<int>> encode(const Matrix& X,
                                                         const Matrix& bounds,
                                                         const std::vector<double>& precision) {
        if (X.empty() || X[0].empty()) {
            throw std::invalid_argument("X 不能为空");
        }

        const std::size_t N = X.size();
        const std::size_t D = X[0].size();
        std::vector<double> low(D), high(D), L(D);
        std::vector<int> widths(D);

        for (std::size_t j = 0; j < D; ++j) {
            low[j] = bounds[j][0];
            high[j] = bounds[j][1];
            L[j] = high[j] - low[j];

            const double temp = std::ceil(L[j] / precision[j]) + 1.0;
            widths[j] = static_cast<int>(std::ceil(std::log2(temp)));
        }

        const int total_bits = std::accumulate(widths.begin(), widths.end(), 0);
        BitMatrix bits(N, std::vector<std::uint8_t>(static_cast<std::size_t>(total_bits), 0));

        for (std::size_t i = 0; i < N; ++i) {
            int start = 0;
            for (std::size_t j = 0; j < D; ++j) {
                const int w = widths[j];
                const std::uint64_t max_num = (std::uint64_t{1} << w) - 1U;
                const double clipped = clip_value(X[i][j], low[j], high[j]);
                const double scaled = (clipped - low[j]) / L[j] * static_cast<double>(max_num);
                auto k = static_cast<std::int64_t>(round_half_to_even(scaled));
                k = std::min<std::int64_t>(std::max<std::int64_t>(k, 0),
                                           static_cast<std::int64_t>(max_num));

                for (int b = 0; b < w; ++b) {
                    const int shift = w - 1 - b;
                    bits[i][static_cast<std::size_t>(start + b)] =
                        static_cast<std::uint8_t>((static_cast<std::uint64_t>(k) >> shift) & 1U);
                }
                start += w;
            }
        }

        return {bits, widths};
    }

    static Matrix decode(const BitMatrix& bits,
                         const Matrix& bounds,
                         const std::vector<int>& widths,
                         const std::vector<double>& /*precision*/) {
        if (bits.empty()) {
            return {};
        }

        const std::size_t N = bits.size();
        const std::size_t D = widths.size();
        const int total_bits = std::accumulate(widths.begin(), widths.end(), 0);
        if (static_cast<int>(bits[0].size()) != total_bits) {
            throw std::invalid_argument("bits 长度与 widths 不匹配");
        }

        Matrix X(N, std::vector<double>(D, 0.0));
        int start = 0;

        for (std::size_t j = 0; j < D; ++j) {
            const int w = widths[j];
            const std::uint64_t max_num = (std::uint64_t{1} << w) - 1U;
            const double low = bounds[j][0];
            const double high = bounds[j][1];

            for (std::size_t i = 0; i < N; ++i) {
                std::uint64_t K = 0;
                for (int b = 0; b < w; ++b) {
                    K = (K << 1U) | static_cast<std::uint64_t>(bits[i][start + b] & 1U);
                }

                const double value =
                    low + static_cast<double>(K) * (high - low) / static_cast<double>(max_num);
                X[i][j] = clip_value(value, low, high);
            }

            start += w;
        }

        return X;
    }

    std::pair<std::vector<double>, double> run(bool verbose = true) {
        auto evaluated = evaluate(pop_);
        Matrix X = std::move(evaluated.first);
        std::vector<double> fit = std::move(evaluated.second);

        std::size_t best_i = argmin(fit);
        best_fit_ = fit[best_i];
        best_bits_ = pop_[best_i];
        best_x_ = X[best_i];

        const double mutation_rate_0 = 4.0 / static_cast<double>(total_bits_);
        const double mutation_rate_1 = 2.0 / static_cast<double>(total_bits_);
        int count = 0;

        for (int gen = 0; gen < generations_; ++gen) {
            const auto sorted = argsort(fit);
            const int elite_count = std::min(elite_k_, pop_size_);
            BitMatrix elites(static_cast<std::size_t>(elite_count));
            for (int i = 0; i < elite_count; ++i) {
                elites[static_cast<std::size_t>(i)] = pop_[sorted[static_cast<std::size_t>(i)]];
            }

            const double denom = static_cast<double>(std::max(1, generations_ - 1));
            const double mutation_rate =
                mutation_rate_0 + (mutation_rate_1 - mutation_rate_0) * (gen / denom);

            BitMatrix parents = selection(fit);
            BitMatrix children = crossover(parents);
            children = mutation(children, mutation_rate);

            for (int i = 0; i < elite_count; ++i) {
                children[static_cast<std::size_t>(i)] = elites[static_cast<std::size_t>(i)];
            }
            pop_ = std::move(children);

            evaluated = evaluate(pop_);
            X = std::move(evaluated.first);
            fit = std::move(evaluated.second);
            best_i = argmin(fit);

            if (fit[best_i] < best_fit_) {
                best_fit_ = fit[best_i];
                best_bits_ = pop_[best_i];
                best_x_ = X[best_i];
                count = 0;
            } else {
                ++count;
            }

            if (count >= 1000) {
                std::cout << "在第 " << (gen + 1) << " 代触发重启\n";
                const int num = static_cast<int>(0.5 * pop_size_);
                const auto worst_sorted = argsort(fit);
                std::uniform_int_distribution<int> bit_dist(0, 1);
                for (int n = 0; n < num; ++n) {
                    const std::size_t idx = worst_sorted[worst_sorted.size() - num + n];
                    for (auto& bit : pop_[idx]) {
                        bit = static_cast<std::uint8_t>(bit_dist(rng_));
                    }
                }

                evaluated = evaluate(pop_);
                X = std::move(evaluated.first);
                fit = std::move(evaluated.second);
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
    std::pair<Matrix, std::vector<double>> evaluate(const BitMatrix& pop_bits) const {
        Matrix X = decode(pop_bits, bounds_, widths_, precision_);
        std::vector<double> fit = f_(X);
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

    BitMatrix selection(const std::vector<double>& fit) {
        BitMatrix parents = pop_;
        for (int i = 0; i < pop_size_; ++i) {
            parents[static_cast<std::size_t>(i)] = pop_[tournament_select(fit)];
        }
        return parents;
    }

    BitMatrix crossover(const BitMatrix& parents) {
        BitMatrix offspring = parents;

        std::vector<int> ends(widths_.size());
        std::partial_sum(widths_.begin(), widths_.end(), ends.begin());
        std::vector<int> starts(widths_.size(), 0);
        for (std::size_t i = 1; i < widths_.size(); ++i) {
            starts[i] = ends[i - 1];
        }

        std::uniform_real_distribution<double> real_dist(0.0, 1.0);
        for (int i = 0; i < pop_size_ - 1; i += 2) {
            if (real_dist(rng_) < crossover_rate_) {
                const auto p1 = offspring[static_cast<std::size_t>(i)];
                const auto p2 = offspring[static_cast<std::size_t>(i + 1)];
                auto child1 = p1;
                auto child2 = p2;

                for (std::size_t j = 0; j < D_; ++j) {
                    if (real_dist(rng_) < 0.5) {
                        const int s = starts[j];
                        const int e = ends[j];
                        for (int pos = s; pos < e; ++pos) {
                            child1[static_cast<std::size_t>(pos)] =
                                p2[static_cast<std::size_t>(pos)];
                            child2[static_cast<std::size_t>(pos)] =
                                p1[static_cast<std::size_t>(pos)];
                        }
                    }
                }

                offspring[static_cast<std::size_t>(i)] = std::move(child1);
                offspring[static_cast<std::size_t>(i + 1)] = std::move(child2);
            }
        }

        return offspring;
    }

    BitMatrix mutation(const BitMatrix& bits, double mutation_rate) {
        BitMatrix out = bits;
        std::uniform_real_distribution<double> real_dist(0.0, 1.0);
        for (auto& individual : out) {
            for (auto& bit : individual) {
                if (real_dist(rng_) < mutation_rate) {
                    bit ^= 1U;
                }
            }
        }
        return out;
    }

    int pop_size_;
    Matrix bounds_;
    std::vector<double> precision_;
    Objective f_;
    double crossover_rate_;
    int generations_;
    int tournament_k_;
    int elite_k_;
    std::mt19937_64 rng_;

    std::size_t D_ = 0;
    std::vector<int> widths_;
    int total_bits_ = 0;
    BitMatrix pop_;

    std::vector<std::uint8_t> best_bits_;
    std::vector<double> best_x_;
    double best_fit_;
};

int main() {
    const int D = 10;
    Matrix bounds(static_cast<std::size_t>(D), std::vector<double>{-5.12, 5.12});
    std::vector<double> precision(static_cast<std::size_t>(D), 0.001);

    GA ga(
        200,
        bounds,
        precision,
        f,
        0.9,
        10000,
        3,
        4,
        1
    );

    auto [best_X, best_fit] = ga.run(true);
    std::cout << std::setprecision(17) << "best_fit: " << best_fit << "\n";
    std::cout << "best_X: " << format_vector(best_X) << "\n";

    return 0;
}

// precision 并不是实际的精度，而是一个精度的上界。
// 比如 precision=0.001 意味着希望精度至少达到 0.001，
// 但实际精度可能更高，取决于实际的二进制编码数量。
