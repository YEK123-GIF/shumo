import numpy as np


def f(X):
    """ZDT1 双目标测试函数(两个目标都最小化)"""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[None, :]

    f1 = X[:, 0]
    if X.shape[1] == 1:
        g = np.ones(X.shape[0])
    else:
        g = 1.0 + 9.0 * np.sum(X[:, 1:], axis=1) / (X.shape[1] - 1)
    f2 = g * (1.0 - np.sqrt(np.clip(f1 / g, 0.0, None)))
    return np.column_stack((f1, f2))


class NSGA2:
    """实数编码 NSGA-II: 快速非支配排序 + 拥挤距离 + SBX 交叉 + 多项式变异"""

    def __init__(
        self,
        pop_size,
        bounds,
        precision=None,
        f=None,
        crossover_rate=0.9,
        mutation_rate=None,
        generations=100,
        tournament_k=2,
        eta_c=20,
        eta_m=20,
        seed=1,
    ):
        # 兼容 NSGA2(pop_size, bounds, f, ...) 这种写法
        if f is None and callable(precision):
            f = precision
            precision = None
        if f is None:
            raise ValueError("必须传入目标函数 f")

        self.pop_size = int(pop_size)
        self.bounds = np.asarray(bounds, dtype=float)
        self.precision = precision  # 实数编码不使用 precision，仅保留接口风格
        self.f = f
        self.crossover_rate = float(crossover_rate)
        self.generations = int(generations)
        self.tournament_k = int(tournament_k)
        self.eta_c = float(eta_c)
        self.eta_m = float(eta_m)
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
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError("crossover_rate 必须在 [0,1] 内")
        if not np.isfinite(self.eta_c) or not np.isfinite(self.eta_m) or self.eta_c <= 0 or self.eta_m <= 0:
            raise ValueError("eta_c 和 eta_m 必须 > 0")

        # 多项式变异通常每个变量以 1/D 的概率变异
        self.mutation_rate = 1.0 / self.D if mutation_rate is None else float(mutation_rate)
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate 必须在 [0,1] 内")

        self.pop = self.rng.uniform(self.low, self.high, size=(self.pop_size, self.D))

        self.best_front_X = None
        self.best_front_F = None

    def evaluate(self, pop):
        """评估实数种群，目标函数需返回形状为 (N,M) 的目标值数组"""
        X = np.clip(np.asarray(pop, dtype=float), self.low, self.high)
        F = np.asarray(self.f(X), dtype=float)

        if F.ndim == 1:
            F = F[:, None]
        if F.ndim != 2 or F.shape[0] != X.shape[0]:
            raise ValueError("目标函数 f 必须返回形状为 (N,M) 的目标值数组")
        if F.shape[1] == 0:
            raise ValueError("目标函数 f 至少需要返回 1 个目标")
        if not np.all(np.isfinite(F)):
            raise ValueError("目标函数 f 返回了非有限目标值")

        return X, F

    @staticmethod
    def dominates(a, b):
        """判断 a 是否支配 b(默认所有目标都最小化)"""
        return np.all(a <= b) and np.any(a < b)

    def fast_non_dominated_sort(self, F):
        """快速非支配排序，返回 fronts 和每个个体的 rank"""
        N = F.shape[0]
        S = [[] for _ in range(N)]
        domination_count = np.zeros(N, dtype=int)
        rank = np.zeros(N, dtype=int)
        fronts = [[]]

        for p in range(N):
            for q in range(N):
                if p == q:
                    continue
                if self.dominates(F[p], F[q]):
                    S[p].append(q)
                elif self.dominates(F[q], F[p]):
                    domination_count[p] += 1

            if domination_count[p] == 0:
                rank[p] = 0
                fronts[0].append(p)

        i = 0
        while i < len(fronts) and fronts[i]:
            next_front = []
            for p in fronts[i]:
                for q in S[p]:
                    domination_count[q] -= 1
                    if domination_count[q] == 0:
                        rank[q] = i + 1
                        next_front.append(q)
            if next_front:
                fronts.append(next_front)
            i += 1

        return [np.asarray(front, dtype=int) for front in fronts], rank

    @staticmethod
    def crowding_distance(F, front):
        """计算某一层 front 内每个个体的拥挤距离"""
        front = np.asarray(front, dtype=int)
        distance = np.zeros(front.size, dtype=float)

        if front.size == 0:
            return distance
        if front.size <= 2:
            distance[:] = np.inf
            return distance

        front_F = F[front]
        M = front_F.shape[1]

        for m in range(M):
            order = np.argsort(front_F[:, m], kind="mergesort")
            distance[order[0]] = np.inf
            distance[order[-1]] = np.inf

            f_min = front_F[order[0], m]
            f_max = front_F[order[-1], m]
            span = f_max - f_min
            if span <= 0:
                continue

            for k in range(1, front.size - 1):
                if np.isinf(distance[order[k]]):
                    continue
                distance[order[k]] += (front_F[order[k + 1], m] - front_F[order[k - 1], m]) / span

        return distance

    def assign_rank_and_crowding(self, F):
        """为整个种群分配 rank 和 crowding"""
        fronts, rank = self.fast_non_dominated_sort(F)
        crowding = np.zeros(F.shape[0], dtype=float)

        for front in fronts:
            crowding[front] = self.crowding_distance(F, front)

        return fronts, rank, crowding

    def tournament_select(self, rank, crowding):
        """基于 rank 和拥挤距离的锦标赛选择"""
        idx = self.rng.integers(0, self.pop_size, size=self.tournament_k)
        best = int(idx[0])

        for candidate in idx[1:]:
            candidate = int(candidate)
            if rank[candidate] < rank[best]:
                best = candidate
            elif rank[candidate] == rank[best]:
                if crowding[candidate] > crowding[best]:
                    best = candidate
                elif crowding[candidate] == crowding[best] and self.rng.random() < 0.5:
                    best = candidate

        return best

    def selection(self, rank, crowding):
        """选择父代"""
        parents = np.empty_like(self.pop)
        for i in range(self.pop_size):
            parents[i] = self.pop[self.tournament_select(rank, crowding)]
        return parents

    def sbx_crossover(self, parents):
        """模拟二进制交叉(Simulated Binary Crossover, SBX)"""
        offspring = parents.copy()
        eps = 1e-14

        for i in range(0, parents.shape[0] - 1, 2):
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
        """兼容 GA.py 的方法名"""
        return self.sbx_crossover(parents)

    def mutation(self, pop):
        """兼容 GA.py 的方法名"""
        return self.polynomial_mutation(pop)

    def environmental_select(self, X, F):
        """从父代+子代中按 NSGA-II 规则选择下一代"""
        fronts, _ = self.fast_non_dominated_sort(F)
        selected = []

        for front in fronts:
            if len(selected) + front.size <= self.pop_size:
                selected.extend(front.tolist())
                continue

            distance = self.crowding_distance(F, front)
            order = np.argsort(-distance, kind="mergesort")
            need = self.pop_size - len(selected)
            selected.extend(front[order[:need]].tolist())
            break

        selected = np.asarray(selected, dtype=int)
        return X[selected].copy(), F[selected].copy()

    def run(self, verbose=True):
        """运行 NSGA-II，返回第一非支配层的决策变量和目标值"""
        X, F = self.evaluate(self.pop)
        self.pop = X.copy()
        fronts, rank, crowding = self.assign_rank_and_crowding(F)
        self.best_front_X = X[fronts[0]].copy()
        self.best_front_F = F[fronts[0]].copy()

        for gen in range(self.generations):
            parents = self.selection(rank, crowding)
            children = self.sbx_crossover(parents)
            children = self.polynomial_mutation(children)
            child_X, child_F = self.evaluate(children)

            combined_X = np.vstack((self.pop, child_X))
            combined_F = np.vstack((F, child_F))

            self.pop, F = self.environmental_select(combined_X, combined_F)
            X = self.pop
            fronts, rank, crowding = self.assign_rank_and_crowding(F)
            self.best_front_X = X[fronts[0]].copy()
            self.best_front_F = F[fronts[0]].copy()

            if verbose and (gen + 1) % max(1, self.generations // 10) == 0:
                f_min = np.min(F, axis=0)
                print(f"第 {gen + 1:4d}代种群 | pareto_front={fronts[0].size} | f_min={f_min}")

        return self.best_front_X, self.best_front_F


if __name__ == "__main__":
    D = 30
    bounds = np.array([[0.0, 1.0]] * D, dtype=float)

    nsga2 = NSGA2(
        pop_size=100,
        bounds=bounds,
        f=f,
        crossover_rate=0.9,
        mutation_rate=None,
        generations=200,
        tournament_k=2,
        eta_c=20,
        eta_m=20,
        seed=1,
    )

    pareto_X, pareto_F = nsga2.run(verbose=True)
    print("pareto_front_size:", pareto_F.shape[0])
    print("pareto_F 前10个点:")
    print(pareto_F[:10])
