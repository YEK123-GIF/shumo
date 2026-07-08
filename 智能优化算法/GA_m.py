import numpy as np


def f(X):
    """目标函数"""
    A = 10
    return A * X.shape[1] + np.sum(X**2 - A * np.cos(2 * np.pi * X), axis=1)


class GA_m:
    """实数编码 GA: 锦标赛选择 + SBX 交叉 + 多项式变异"""

    def __init__(
        self,
        pop_size,
        bounds,
        precision=None,
        f=None,
        crossover_rate=0.9,
        mutation_rate=None,
        generations=100,
        tournament_k=3,
        elite_k=2,
        eta_c=20,
        eta_m=20,
        seed=1,
        restart_patience=1000,
    ):
        # 兼容 GA_m(pop_size, bounds, f, ...) 这种写法
        if f is None and callable(precision):
            f = precision
            precision = None
        if f is None:
            raise ValueError("必须传入目标函数 f")

        self.pop_size = int(pop_size)
        self.bounds = np.asarray(bounds, dtype=float)
        self.precision = precision  # 实数编码不使用 precision，仅保留旧接口兼容
        self.f = f
        self.crossover_rate = float(crossover_rate)
        self.generations = int(generations)
        self.tournament_k = int(tournament_k)
        self.elite_k = int(elite_k)
        self.eta_c = float(eta_c)  # SBX 分布指数，越大越接近父代
        self.eta_m = float(eta_m)  # 多项式变异分布指数，越大变异越小
        self.restart_patience = None if restart_patience is None else int(restart_patience)
        self.rng = np.random.default_rng(seed)

        if self.bounds.ndim != 2 or self.bounds.shape[1] != 2:
            raise ValueError("bounds 形状必须是 (D,2)")
        if not np.all(np.isfinite(self.bounds)):
            raise ValueError("bounds 必须是有限数")
        self.D = self.bounds.shape[0]
        if self.D <= 0:
            raise ValueError("bounds 至少需要包含 1 个维度")

        self.low = self.bounds[:, 0]
        self.high = self.bounds[:, 1]
        if np.any(self.high <= self.low):
            raise ValueError("每维上界必须大于下界")

        if self.pop_size <= 0:
            raise ValueError("pop_size 必须 > 0")
        if self.generations < 0:
            raise ValueError("generations 必须 >= 0")
        if self.tournament_k <= 0:
            raise ValueError("tournament_k 必须 > 0")
        if self.elite_k < 0 or self.elite_k > self.pop_size:
            raise ValueError("elite_k 必须在 [0, pop_size] 内")
        if not np.isfinite(self.eta_c) or not np.isfinite(self.eta_m) or self.eta_c <= 0 or self.eta_m <= 0:
            raise ValueError("eta_c 和 eta_m 必须 > 0")
        if self.restart_patience is not None and self.restart_patience <= 0:
            raise ValueError("restart_patience 必须 > 0，或设为 None 关闭重启")

        # 多项式变异通常每个变量以 1/D 的概率变异
        self.mutation_rate = 1.0 / self.D if mutation_rate is None else float(mutation_rate)
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError("crossover_rate 必须在 [0,1] 内")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate 必须在 [0,1] 内")

        self.pop = self.rng.uniform(self.low, self.high, size=(self.pop_size, self.D))

        self.best_x = None
        self.best_fit = np.inf

    def evaluate(self, pop):
        """评估实数种群"""
        X = np.clip(np.asarray(pop, dtype=float), self.low, self.high)
        fit = np.asarray(self.f(X), dtype=float)
        if fit.shape != (X.shape[0],):
            raise ValueError("目标函数 f 必须返回形状为 (N,) 的适应度数组")
        return X, fit

    def tournament_select(self, fit):
        """锦标赛选择"""
        idx = self.rng.integers(0, self.pop_size, size=self.tournament_k)
        return idx[np.argmin(fit[idx])]

    def selection(self, fit):
        """选择父代"""
        parents = np.empty_like(self.pop)
        for i in range(self.pop_size):
            parents[i] = self.pop[self.tournament_select(fit)]
        return parents

    def sbx_crossover(self, parents):
        """模拟二进制交叉(Simulated Binary Crossover, SBX)"""
        offspring = parents.copy()
        eps = 1e-14

        for i in range(0, self.pop_size - 1, 2):
            if self.rng.random() >= self.crossover_rate:
                continue

            p1 = parents[i].copy()
            p2 = parents[i + 1].copy()
            c1 = p1.copy()
            c2 = p2.copy()

            for j in range(self.D):
                if self.rng.random() > 0.5 or abs(p1[j] - p2[j]) <= eps:
                    continue

                x1 = min(p1[j], p2[j])
                x2 = max(p1[j], p2[j])
                yl = self.low[j]
                yu = self.high[j]
                rand = self.rng.random()

                beta = 1.0 + 2.0 * (x1 - yl) / (x2 - x1)
                alpha = 2.0 - beta ** -(self.eta_c + 1.0)
                if rand <= 1.0 / alpha:
                    betaq = (rand * alpha) ** (1.0 / (self.eta_c + 1.0))
                else:
                    betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (self.eta_c + 1.0))
                child1 = 0.5 * ((x1 + x2) - betaq * (x2 - x1))

                beta = 1.0 + 2.0 * (yu - x2) / (x2 - x1)
                alpha = 2.0 - beta ** -(self.eta_c + 1.0)
                if rand <= 1.0 / alpha:
                    betaq = (rand * alpha) ** (1.0 / (self.eta_c + 1.0))
                else:
                    betaq = (1.0 / (2.0 - rand * alpha)) ** (1.0 / (self.eta_c + 1.0))
                child2 = 0.5 * ((x1 + x2) + betaq * (x2 - x1))

                child1 = np.clip(child1, yl, yu)
                child2 = np.clip(child2, yl, yu)

                if self.rng.random() < 0.5:
                    c1[j] = child2
                    c2[j] = child1
                else:
                    c1[j] = child1
                    c2[j] = child2

            offspring[i] = c1
            offspring[i + 1] = c2

        return offspring

    def polynomial_mutation(self, pop):
        """多项式变异(Polynomial Mutation)"""
        out = pop.copy()
        mutate = self.rng.random(out.shape) < self.mutation_rate
        mut_pow = 1.0 / (self.eta_m + 1.0)

        for i in range(out.shape[0]):
            for j in range(self.D):
                if not mutate[i, j]:
                    continue

                x = out[i, j]
                xl = self.low[j]
                xu = self.high[j]
                span = xu - xl
                if span <= 0:
                    continue

                delta1 = (x - xl) / span
                delta2 = (xu - x) / span
                rand = self.rng.random()

                if rand < 0.5:
                    xy = 1.0 - delta1
                    val = 2.0 * rand + (1.0 - 2.0 * rand) * xy ** (self.eta_m + 1.0)
                    deltaq = val**mut_pow - 1.0
                else:
                    xy = 1.0 - delta2
                    val = 2.0 * (1.0 - rand) + 2.0 * (rand - 0.5) * xy ** (self.eta_m + 1.0)
                    deltaq = 1.0 - val**mut_pow

                out[i, j] = np.clip(x + deltaq * span, xl, xu)

        return out

    def crossover(self, parents):
        """兼容原 GA.py 的方法名"""
        return self.sbx_crossover(parents)

    def mutation(self, pop):
        """兼容原 GA.py 的方法名"""
        return self.polynomial_mutation(pop)

    def run(self, verbose=True):
        """运行 GA，返回最优解和最优适应度"""
        X, fit = self.evaluate(self.pop)
        best_i = int(np.argmin(fit))
        self.best_fit = float(fit[best_i])
        self.best_x = X[best_i].copy()
        count = 0

        for gen in range(self.generations):
            elite_idx = np.argsort(fit)[: self.elite_k]
            elites = self.pop[elite_idx].copy()

            parents = self.selection(fit)
            children = self.sbx_crossover(parents)
            children = self.polynomial_mutation(children)

            children[: self.elite_k] = elites
            self.pop = np.clip(children, self.low, self.high)

            X, fit = self.evaluate(self.pop)
            best_i = int(np.argmin(fit))
            if float(fit[best_i]) < self.best_fit:
                self.best_fit = float(fit[best_i])
                self.best_x = X[best_i].copy()
                count = 0
            else:
                count += 1

            if self.restart_patience is not None and count >= self.restart_patience:
                print(f"在第 {gen + 1} 代触发重启")
                num = max(1, int(0.5 * self.pop_size))
                worst = np.argsort(fit)[-num:]
                self.pop[worst] = self.rng.uniform(self.low, self.high, size=(num, self.D))
                X, fit = self.evaluate(self.pop)
                best_i = int(np.argmin(fit))
                if float(fit[best_i]) < self.best_fit:
                    self.best_fit = float(fit[best_i])
                    self.best_x = X[best_i].copy()
                count = 0

            if verbose and (gen + 1) % max(1, self.generations // 10) == 0:
                print(f"第 {gen + 1:4d}代种群 | best_fit={self.best_fit:.6g}")

        return self.best_x, self.best_fit


GA = GA_m


if __name__ == "__main__":
    D = 10
    bounds = np.array([[-5.12, 5.12]] * D, dtype=float)

    ga = GA_m(
        pop_size=200,
        bounds=bounds,
        f=f,
        crossover_rate=0.9,
        mutation_rate=None,
        generations=10000,
        elite_k=4,
        eta_c=20,
        eta_m=20,
        seed=1,
    )

    best_X, best_fit = ga.run(verbose=True)
    print("best_fit:", best_fit)
    print("best_X:", best_X)
