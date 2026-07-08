import numpy as np

def f(X):
    """目标函数"""
    A = 10
    return A * X.shape[1] + np.sum(X**2 - A * np.cos(2 * np.pi * X), axis=1)

class GA:
    def __init__(self,
                 pop_size,
                 bounds,
                 precision,
                 f,
                 crossover_rate=0.7,
                 generations=100,
                 tournament_k=3,
                 elite_k=2,
                 seed=1
                 ):
        
        self.pop_size = int(pop_size) # 种群数量
        self.bounds = np.asarray(bounds, dtype=float)        # (D,2)
        self.precision = np.asarray(precision, dtype=float)  # (D,)
        self.f = f
        self.crossover_rate = float(crossover_rate) # 交叉率
        self.generations = int(generations) # 迭代次数
        self.tournament_k = int(tournament_k) # 锦标赛规模
        self.elite_k = int(elite_k) # 精英保留数量
        self.rng = np.random.default_rng(seed) # 创建一个只属于这个 GA 实例的随机数生成器 不受全局随机状态影响

        if np.any(self.precision <= 0):
            raise ValueError("precision 必须 > 0")
        if self.bounds.ndim != 2 or self.bounds.shape[1] != 2:
            raise ValueError("bounds 形状必须是 (D,2)")
        self.D = self.bounds.shape[0]
        if self.precision.shape != (self.D,):
            raise ValueError("precision 必须是 (D,)")

        low = self.bounds[:, 0]
        high = self.bounds[:, 1]
        if np.any(high <= low):
            raise ValueError("每维上界必须大于下界")

        # 得到total_bits(所有维的总位数，也是染色体长度)
        _, self.widths = self.encode(np.zeros(self.D), self.bounds, self.precision)
        self.total_bits = int(np.sum(self.widths))

        # 初始化种群(初始的二进制编码)
        self.pop = self.rng.integers(0, 2, size=(self.pop_size, self.total_bits), dtype=np.uint8) # (pop_size, total_bits) 

        self.best_bits = None
        self.best_x = None
        self.best_fit = np.inf

    @staticmethod
    def encode(X, bounds, precision):
        # 二进制编码
        X = np.asarray(X, dtype=float)
        if X.ndim == 1: # 如果只有一个样本
            X = X[None, :]

        bounds = np.asarray(bounds, dtype=float)
        precision = np.asarray(precision, dtype=float)

        N, D = X.shape
        low = bounds[:, 0]
        high = bounds[:, 1]
        L = high - low


        # precision 用来估算每一维需要多少二进制位；实际解码步长由 width 决定
        temp = np.ceil(L / precision) + 1 # np.ceil()向上取整
        widths = np.ceil(np.log2(temp)).astype(np.int64) # 得到二进制串长度

        Xc = np.clip(X, low, high)

        max_num = (1 << widths) - 1 # 2^n - 1 # 二进制后能表示的最大的数
        k = np.round((Xc - low) / L * max_num).astype(np.int64)
        K = np.clip(k, 0, max_num).astype(np.int64) # 得到整数编码 # 这里的clip为了防止round()溢出

        bit_chunks = []
        for j in range(D):
            w = int(widths[j]) # 取出第 j 个维度需要的二进制位数（转为整数，避免浮点类型问题）
            shifts = np.arange(w-1, -1, -1, dtype=np.int64) # 生成「移位次数数组」，用于从高位到低位拆分二进制数（倒序排列是关键）例如 w=4 → shifts = [3,2,1,0]（对应 4 位二进制的第 3 位、第 2 位、第 1 位、第 0 位）
            # .astype(np.uint8)将bj的每一个元素转成uint8 因为这些元素是0/1 省内存
            bj = ((K[:, j:j+1] >> shifts) & 1).astype(np.uint8) # K[:, j:j+1]取第 j 维度的所有样本整数编码（保持二维） K[:,j] 会返回一维数组（[5]），与二维的 shifts 广播时可能维度不匹配；j:j+1 切片能强制保持二维，确保运算兼容
            bit_chunks.append(bj) # bj是所有样本当前维度的二进制

        bits = np.concatenate(bit_chunks, axis=1) # concatenate之后得到所有样本所有维度的二进制
        return bits, widths

    @staticmethod
    def decode(bits, bounds, widths, precision):
        # 二进制解码
        bits = np.asarray(bits, dtype=np.uint8)
        if bits.ndim == 1: # 如果只有一个样本
            bits = bits[None, :]

        bounds = np.asarray(bounds, dtype=float)
        widths = np.asarray(widths, dtype=np.int64)
        # precision 已经体现在 widths 中；解码时把所有编码均匀映射到 [low, high]

        N, total_bits = bits.shape
        D = widths.size
        if total_bits != int(np.sum(widths)):
            raise ValueError("bits 长度与 widths 不匹配")

        low = bounds[:, 0]
        high = bounds[:, 1]

        X = np.empty((N, D), dtype=float)
        start = 0
        for j in range(D):
            w = int(widths[j]) # 当前维度的二进制串长度n
            chunk = bits[:, start:start+w].astype(np.int64) # 当前维度的二进制 
            start += w # 更新start

            weights = (1 << np.arange(w - 1, -1, -1, dtype=np.int64))
            K = chunk @ weights  # (N,) # 得到了整数编码

            max_num = (1 << w) - 1
            X[:, j] = low[j] + K * (high[j] - low[j]) / max_num  # 得到实际数值

        return np.clip(X, low, high) # 仅防止浮点误差导致越界

    def evaluate(self, pop_bits):
        """评估"""
        X = self.decode(pop_bits, self.bounds, self.widths, self.precision)
        fit = self.f(X)  # (N,)
        return X, fit

    def tournament_select(self, fit):
        """锦标赛选择"""
        idx = self.rng.integers(0, self.pop_size, size=self.tournament_k) # 生成指定范围的随机整数数组
        return idx[np.argmin(fit[idx])]

    def selection(self, fit):
        """选择父代(会重复选择好的个体)"""
        parents = np.empty_like(self.pop)
        for i in range(self.pop_size):
            parents[i] = self.pop[self.tournament_select(fit)] # 根据锦标赛选择来 重复 选择好的父代
        return parents

    def crossover(self, parents):
        """按维度均匀交叉: 每一维50%概率来自父1/父2"""
        offspring = parents.copy() # numpy数组的深拷贝

        # 维度块起止
        ends = np.cumsum(self.widths).astype(int)

        """
        np.r_() 是 NumPy 提供的按行方向拼接数组的便捷工具
        (r 代表 row, 行)，本质等价于 np.concatenate(..., axis=0),
        但语法更简洁，还支持 “切片生成数组 + 拼接” 的组合操作，是日常开发中替代繁琐拼接代码的常用技巧。
        """
        starts = np.r_[0, ends[:-1]] 

        for i in range(0, self.pop_size - 1, 2):
            if self.rng.random() < self.crossover_rate:
                p1 = offspring[i].copy() # .copy() 防止修改原数据
                p2 = offspring[i+1].copy()
                child1 = p1.copy()
                child2 = p2.copy()

                # 每个维度独立决定是否交换这一整块
                mask = self.rng.random(self.D) < 0.5
                for j in range(self.D):
                    if mask[j]:
                        s, e = starts[j], ends[j]
                        child1[s:e] = p2[s:e]
                        child2[s:e] = p1[s:e]

                offspring[i] = child1
                offspring[i+1] = child2

        return offspring

    def mutation(self, bits, mutation_rate=0.05):
        """变异(按位翻转)"""
        flip = self.rng.random(bits.shape) < mutation_rate
        out = bits.copy()
        out[flip] ^= 1
        return out

    def run(self, verbose=True):
        # 初始评估
        X, fit = self.evaluate(self.pop)
        best_i = int(np.argmin(fit))
        self.best_fit = float(fit[best_i])
        self.best_bits = self.pop[best_i].copy()
        self.best_x = X[best_i].copy()
        mutation_rate_0 = 4.0 / self.total_bits
        mutation_rate_1 = 2.0 / self.total_bits
        count = 0 # 记录未改进代数

        for gen in range(self.generations):
            # 精英保留
            elite_idx = np.argsort(fit)[:self.elite_k]
            elites = self.pop[elite_idx].copy()

            #变异率线性退火
            mutation_rate = mutation_rate_0 + (mutation_rate_1 - mutation_rate_0) * (gen / max(1, (self.generations - 1))) # max防止除以0

            # 选择 交叉 变异
            parents = self.selection(fit)
            children = self.crossover(parents)
            children = self.mutation(children, mutation_rate)

            # 回填精英 
            children[:self.elite_k] = elites # 将精英个体放回下一代种群 就是把新一代前 elite_k 个位置直接替换成上一代最好的个体 因为新个体的效果是随机分布的
            self.pop = children

            # 评估
            X, fit = self.evaluate(self.pop)
            best_i = int(np.argmin(fit))
            if float(fit[best_i]) < self.best_fit:
                self.best_fit = float(fit[best_i])
                self.best_bits = self.pop[best_i].copy()
                self.best_x = X[best_i].copy()
                count = 0
            else:
                count += 1

            # 重启策略
            if count >= 1000:
                print(f"在第 {gen + 1} 代触发重启")
                # 重启最差50%
                num = int(0.5 * self.pop_size)
                worst = np.argsort(fit)[-num:]
                self.pop[worst] = self.rng.integers(0, 2, size=(num, self.total_bits), dtype=np.uint8)
                X, fit = self.evaluate(self.pop)
                count = 0
            
            if verbose and (gen + 1) % max(1, self.generations // 10) == 0:
                print(f"第 {gen + 1:4d}代种群 | best_fit={self.best_fit:.6g}")

        return self.best_x, self.best_fit

if __name__ == "__main__":

    D = 10
    bounds = np.array([[-5.12, 5.12]] * D, dtype=float)
    precision = np.array([0.001] * D, dtype=float)

    ga = GA(
        pop_size=200,
        bounds=bounds,
        precision=precision,
        f=f,
        crossover_rate=0.9,
        generations=10000,
        elite_k=4,
        seed=1
    )

    best_X, best_fit = ga.run(verbose=True)
    print("best_fit:", best_fit)
    print("best_X:", best_X)

"""precision并不是实际的精度 而是一个精度的上界 比如precision=0.001 意味着我们希望精度至少达到0.001 但实际精度可能更高 取决于实际的二进制编码数量"""
