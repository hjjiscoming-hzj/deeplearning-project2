import numpy as np
import pandas as pd
from scipy.linalg import solve_sylvester
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.cluster import KMeans  # 新增：用于软任务分组的聚类
from huangzhj.logger import create_logger
import warnings

# 忽略数值计算警告
warnings.filterwarnings('ignore')


class M_CMTSCN_K:
    """
    自适应目标优先级与软任务分组级联网络 (M-CMTSCN-Final)
    核心机制：
    1. 动态优先级：根据实时 R2 指数级调整目标权重，强制攻克难点目标。
    2. 增强型级联：融合了 M-CBSCN 的深度特征提取与 MTSCN 的目标相关性建模。
    3. 软任务分组 (MMoE思想)：底层共享特征，高层通过残差相关性K-Means自动聚类并分化出专家节点分支。
    """

    def __init__(self, M=3, L_n=100, T_max=100, lam=0.03125, lambda_1=1e-4, lambda_2=0.05, r=0.98, K_groups=2,
                 logger=None,
                 targets=None):
        self.M = M  # 级联组数
        self.L_n = L_n  # 每组节点数
        self.T_max = T_max  # 随机配置候选节点数
        self.lam = lam  # 稀疏编码正则化参数
        self.lambda_1 = lambda_1  # 输出权重正则化
        self.lambda_2 = lambda_2  # 结构矩阵正则化
        self.r = r  # 监督机制参数
        self.K_groups = K_groups  # 新增：任务软分组的簇(专家分支)数量
        self.targets = targets  # 接收目标列名列表，用于日志打印

        self.W_list = []
        self.b_list = []
        self.Beta = None
        self.U = None
        self.priority_weights = None  # 目标优先级权重

        # 如果未传入 logger，则创建一个默认的
        if logger is None:
            self.logger = create_logger('./log')
        else:
            self.logger = logger

    def _sparse_coding(self, K):
        """阶段 1: 稀疏编码优化随机特征"""
        T_max = K.shape[1]
        Z = np.eye(T_max)
        kappa = 1e-8
        for _ in range(10):
            row_norms = np.linalg.norm(Z, axis=1)
            Theta = np.diag(1.0 / (row_norms + kappa))
            Z = np.linalg.pinv(K.T @ K + self.lam * Theta) @ (K.T @ K)
        return Z

    def _update_U(self, H_beta, T):
        """迭代更新结构矩阵 U"""
        m = T.shape[1]
        U_curr = np.eye(m) if self.U is None else self.U
        HB_T_HB = H_beta.T @ H_beta
        HB_T_T = H_beta.T @ T
        eps = 1e-8
        for _ in range(10):
            D = np.diag([1.0 / (2.0 * np.sqrt(np.sum(U_curr[i, :] ** 2) + eps)) for i in range(m)])
            U_next = np.linalg.pinv(HB_T_HB + self.lambda_2 * D) @ HB_T_T
            if np.linalg.norm(U_next - U_curr) < 1e-5: break
            U_curr = U_next
        return U_curr

    def _solve_beta_sylvester(self, H, T, U):
        """利用 Sylvester 方程求解 Beta"""
        HTH = H.T @ H
        HTH_inv = np.linalg.pinv(HTH)
        A = self.lambda_1 * HTH_inv
        B = U @ U.T
        C = (HTH_inv @ H.T @ T) @ U.T
        try:
            return solve_sylvester(A, B, C)
        except:
            return (HTH_inv @ H.T @ T) @ np.linalg.pinv(U)

    def _supervisory_mechanism(self, X_input, E_prev, active_targets=None):
        """监督机制：基于动态权重筛选最佳节点 (引入专家的定向视野)"""
        d, m = X_input.shape[1], E_prev.shape[1]
        if self.priority_weights is None:
            self.priority_weights = np.ones(m)

        # 如果未指定活跃目标，则当前节点为全局通用节点，关注所有目标
        if active_targets is None:
            active_targets = list(range(m))

        Z_init = np.random.uniform(-1, 1, (d, self.T_max))
        K = X_input @ Z_init
        W_candidates = Z_init @ self._sparse_coding(K)
        b_candidates = np.random.uniform(-1, 1, self.T_max)

        best_node, max_xi = None, -np.inf
        for i in range(self.T_max):
            w, b = W_candidates[:, [i]], b_candidates[i]
            h = expit(X_input @ w + b)
            h_norm = h.T @ h
            xi_sum = 0

            # 【软分组核心修改】：节点仅评估分配给它的目标簇
            for q in active_targets:
                e_q = E_prev[:, [q]]
                individual_xi = (e_q.T @ h) ** 2 / (h_norm + 1e-9) - (1 - self.r) * (e_q.T @ e_q)
                xi_sum += self.priority_weights[q] * individual_xi

            if xi_sum > max_xi:
                max_xi, best_node = xi_sum, (w, b)
        return best_node

    def fit(self, X, Y):
        N, m = Y.shape
        H_all = np.empty((N, 0))
        self.U = np.eye(m)
        L_total = self.M * self.L_n

        self.logger.info(f"训练开始 (M={self.M}, L_n={self.L_n}, 启用软分组: K={self.K_groups})...")

        L = 0
        for n in range(self.M):
            self.logger.info(f"-> 正在训练级联组 {n + 1}/{self.M}...")

            # 【软分组聚类逻辑】：从第二个级联组开始，执行残差聚类进行任务分组
            task_groups = [list(range(m))]  # 默认全局为1组

            if n > 0 and m > 1 and self.K_groups > 1:
                E_curr_for_cluster = Y - (H_all @ self.Beta @ self.U)
                # 计算目标残差间的皮尔逊相关系数
                corr_matrix = np.corrcoef(E_curr_for_cluster.T)
                corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)  # 防止除零或常量导致的NaN
                dist_matrix = 1.0 - np.abs(corr_matrix)  # 转换为距离矩阵

                # 执行 K-Means
                actual_k = min(self.K_groups, m)
                kmeans = KMeans(n_clusters=actual_k, random_state=42)
                labels = kmeans.fit_predict(dist_matrix)

                task_groups = []
                for k in range(actual_k):
                    group_indices = np.where(labels == k)[0].tolist()
                    if group_indices:
                        task_groups.append(group_indices)
                        if self.targets is not None:
                            group_names = [self.targets[idx] for idx in group_indices]
                            self.logger.info(f"   [聚类分组] 专家分支 {len(task_groups)} 负责目标: {group_names}")
                        else:
                            self.logger.info(f"   [聚类分组] 专家分支 {len(task_groups)} 负责索引: {group_indices}")

            X_cascade = np.hstack([X, H_all]) if n > 0 else X
            W_group, b_group = [], []

            # 计算每个任务簇应分配的专家节点数
            nodes_per_group = self.L_n // len(task_groups)

            # 按专家分支依次生成节点
            for g_idx, active_targets in enumerate(task_groups):
                n_nodes_to_generate = nodes_per_group
                # 处理除不尽的情况，把余数节点给最后一个分支
                if g_idx == len(task_groups) - 1:
                    n_nodes_to_generate += self.L_n % len(task_groups)

                if len(task_groups) > 1:
                    self.logger.info(f"   * 开始生成专家分支 {g_idx + 1} 的 {n_nodes_to_generate} 个专属节点...")

                for j in range(n_nodes_to_generate):
                    # 动态更新优先级权重 (从第二个节点开始)
                    if L > 0:
                        current_pred = H_all @ self.Beta @ self.U
                        res_sq = np.sum((Y - current_pred) ** 2, axis=0)
                        tot_sq = np.sum((Y - np.mean(Y, axis=0)) ** 2, axis=0)
                        r2_current = 1 - res_sq / (tot_sq + 1e-9)

                        # 权重计算：R2 越低，权重越高
                        self.priority_weights = np.exp(1.0 - np.clip(r2_current, 0, 1))
                        self.priority_weights /= np.sum(self.priority_weights)
                        self.priority_weights *= m

                    E_curr = Y - (H_all @ self.Beta @ self.U if self.Beta is not None else 0)

                    # 生成针对专属目标的节点
                    node = self._supervisory_mechanism(X_cascade, E_curr, active_targets)
                    if node is None: continue

                    w, b = node
                    W_group.append(w)
                    b_group.append(b)
                    h_new = expit(X_cascade @ w + b)
                    H_all = np.hstack([H_all, h_new])
                    L += 1

                    if L % 10 == 0:
                        self.logger.info(f"     已添加节点: {L}/{L_total}")

                    for _ in range(3):
                        self.Beta = self._solve_beta_sylvester(H_all, Y, self.U)
                        self.U = self._update_U(H_all @ self.Beta, Y)

            self.W_list.append(W_group)
            self.b_list.append(b_group)

            # 打印每组完成后的所有目标实时权重（带列名对齐打印）
            self.logger.info(f"-> 级联组 {n + 1}/{self.M} 训练完成，各目标实时权重:")
            current_weights = self.priority_weights if self.priority_weights is not None else np.ones(m)

            if self.targets is not None and len(self.targets) == m:
                for t_name, w_val in zip(self.targets, current_weights):
                    self.logger.info(f"   {t_name:15s}: {w_val:.4f}")
            else:
                weights_str = ", ".join([f"{w:.4f}" for w in current_weights])
                self.logger.info(f"   [{weights_str}]")
            self.logger.info("-" * 30)

        self.logger.info("模型训练完成。")
        # 输出详细权重统计信息
        self._output_weight_info()

    def _output_weight_info(self):
        """输出模型权重维数与统计信息"""
        self.logger.info("\n" + "=" * 30)
        self.logger.info("模型权重信息汇总")
        self.logger.info("=" * 30)

        self.logger.info(f"1. 级联结构 (Hidden Layers): 共 {len(self.W_list)} 组")
        total_nodes = 0
        for i, (w_g, b_g) in enumerate(zip(self.W_list, self.b_list)):
            group_nodes = len(w_g)
            input_dim = w_g[0].shape[0] if group_nodes > 0 else 0
            self.logger.info(f"   - Group {i + 1}: {group_nodes} 节点, 输入维度 {input_dim}")
            total_nodes += group_nodes
        self.logger.info(f"   - 总隐藏节点数: {total_nodes}")

        if self.Beta is not None:
            self.logger.info(f"\n2. 输出权重矩阵 (Beta): {self.Beta.shape}")
            self.logger.info(f"   - 均值: {np.mean(self.Beta):.4f}, Std: {np.std(self.Beta):.4f}")
            self.logger.info(f"   - Max : {np.max(self.Beta):.4f}, Min: {np.min(self.Beta):.4f}")

        if self.U is not None:
            self.logger.info(f"\n3. 结构矩阵 (U) - 目标相关性矩阵: {self.U.shape}")
            pd.options.display.max_columns = None
            pd.options.display.width = 1000
            pd.options.display.precision = 3
            self.logger.info(pd.DataFrame(self.U))
        self.logger.info("=" * 30 + "\n")

    def predict(self, X):
        N = X.shape[0]
        H_predict = np.empty((N, 0))
        for n in range(self.M):
            X_cas = np.hstack([X, H_predict]) if n > 0 else X
            current_out = [expit(X_cas @ self.W_list[n][j] + self.b_list[n][j]) for j in range(len(self.W_list[n]))]
            H_predict = np.hstack([H_predict, np.hstack(current_out)])
        return (H_predict @ self.Beta) @ self.U