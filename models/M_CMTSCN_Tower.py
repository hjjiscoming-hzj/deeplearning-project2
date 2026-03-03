import numpy as np
import pandas as pd
from scipy.linalg import solve_sylvester
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from huangzhj.logger import create_logger
import warnings

# 忽略数值计算警告
warnings.filterwarnings('ignore')


class M_CMTSCN_Tower:
    """
    自适应目标优先级与独立双塔级联网络 (Dual-Tower M-CMTSCN-Final)
    核心机制：
    1. 动态优先级：根据实时 R2 指数级调整特定塔内的目标权重。
    2. 共享底层 (Shared Bottom)：首层级联提取全局通用物理特征。
    3. 独立双塔 (Independent Towers)：从第二层开始网络分叉，彻底解耦 Area 和 Peak 的 Sylvester 求解空间，消除负迁移。
    """

    def __init__(self, M=3, L_n=100, T_max=100, lam=0.03125, lambda_1=1e-4, lambda_2=0.05, r=0.98, logger=None,
                 targets=None):
        self.M = M
        self.L_n = L_n
        self.T_max = T_max
        self.lam = lam
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.r = r
        self.targets = targets

        # 共享底层参数
        self.W_shared = []
        self.b_shared = []

        # Area 塔独立参数
        self.W_area_list = []
        self.b_area_list = []
        self.Beta_area = None
        self.U_area = None

        # Peak 塔独立参数
        self.W_peak_list = []
        self.b_peak_list = []
        self.Beta_peak = None
        self.U_peak = None

        if logger is None:
            self.logger = create_logger('./log')
        else:
            self.logger = logger

    def _sparse_coding(self, K):
        T_max = K.shape[1]
        Z = np.eye(T_max)
        kappa = 1e-8
        for _ in range(10):
            row_norms = np.linalg.norm(Z, axis=1)
            Theta = np.diag(1.0 / (row_norms + kappa))
            Z = np.linalg.pinv(K.T @ K + self.lam * Theta) @ (K.T @ K)
        return Z

    def _update_U(self, H_beta, T):
        m = T.shape[1]
        U_curr = np.eye(m)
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
        HTH = H.T @ H
        HTH_inv = np.linalg.pinv(HTH)
        A = self.lambda_1 * HTH_inv
        B = U @ U.T
        C = (HTH_inv @ H.T @ T) @ U.T
        try:
            return solve_sylvester(A, B, C)
        except:
            return (HTH_inv @ H.T @ T) @ np.linalg.pinv(U)

    def _supervisory_mechanism(self, X_input, E_prev, priority_weights):
        """定向监督机制：只评估特定塔内的残差和权重"""
        d, m = X_input.shape[1], E_prev.shape[1]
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

            for q in range(m):
                e_q = E_prev[:, [q]]
                individual_xi = (e_q.T @ h) ** 2 / (h_norm + 1e-9) - (1 - self.r) * (e_q.T @ e_q)
                xi_sum += priority_weights[q] * individual_xi

            if xi_sum > max_xi:
                max_xi, best_node = xi_sum, (w, b)
        return best_node

    def _train_tower(self, X_base, H_shared, Y_target, tower_name, target_names):
        """独立塔训练逻辑抽象化"""
        N, m_task = Y_target.shape
        H_tower = H_shared.copy()
        W_list, b_list = [], []
        Beta, U = None, np.eye(m_task)

        if self.M <= 1:
            Beta = self._solve_beta_sylvester(H_tower, Y_target, U)
            U = self._update_U(H_tower @ Beta, Y_target)
            return W_list, b_list, Beta, U

        priority_weights = np.ones(m_task)

        for n in range(1, self.M):
            self.logger.info(f"   -> 正在训练 {tower_name} 独立塔 (级联层 {n + 1}/{self.M})...")
            W_group, b_group = [], []

            # 【修复 BUG 核心点】：确保整个级联组内的输入维度是被固定的！
            X_cascade = np.hstack([X_base, H_tower])

            for j in range(self.L_n):
                if H_tower.shape[1] > 0 and Beta is not None:
                    current_pred = H_tower @ Beta @ U
                    res_sq = np.sum((Y_target - current_pred) ** 2, axis=0)
                    tot_sq = np.sum((Y_target - np.mean(Y_target, axis=0)) ** 2, axis=0)
                    r2_current = 1 - res_sq / (tot_sq + 1e-9)

                    priority_weights = np.exp(1.0 - np.clip(r2_current, 0, 1))
                    priority_weights /= np.sum(priority_weights)
                    priority_weights *= m_task

                E_curr = Y_target - (H_tower @ Beta @ U if Beta is not None else 0)
                node = self._supervisory_mechanism(X_cascade, E_curr, priority_weights)
                if node is None: continue

                w, b = node
                W_group.append(w)
                b_group.append(b)
                h_new = expit(X_cascade @ w + b)
                H_tower = np.hstack([H_tower, h_new])

                # 每添加几个节点就局部微调一下当前塔的方程
                for _ in range(2):
                    Beta = self._solve_beta_sylvester(H_tower, Y_target, U)
                    U = self._update_U(H_tower @ Beta, Y_target)

            W_list.append(W_group)
            b_list.append(b_group)

            self.logger.info(f"   * {tower_name} 塔当前层训练完成，专属目标实时权重:")
            for t_name, w_val in zip(target_names, priority_weights):
                self.logger.info(f"     {t_name:15s}: {w_val:.4f}")
            self.logger.info("-" * 30)

        return W_list, b_list, Beta, U

    def fit(self, X, Y):
        N, m = Y.shape
        self.logger.info(f"训练开始 (M={self.M}, L_n={self.L_n}, 启用共享底层+独立双塔架构)...")

        # 1. 目标拆分解耦
        self.area_idx = [i for i, t in enumerate(self.targets) if 'Area' in t]
        self.peak_idx = [i for i, t in enumerate(self.targets) if 'Peak' in t]

        Y_area = Y[:, self.area_idx]
        Y_peak = Y[:, self.peak_idx]

        area_names = [self.targets[i] for i in self.area_idx]
        peak_names = [self.targets[i] for i in self.peak_idx]

        # ==========================================
        # 阶段一：训练共享底层 (Shared Bottom)
        # ==========================================
        self.logger.info(f"\n[阶段一] 正在训练共享特征提取层 (级联层 1/{self.M})...")
        H_shared = np.empty((N, 0))
        priority_weights_global = np.ones(m)
        Beta_global, U_global = None, np.eye(m)

        for j in range(self.L_n):
            E_curr = Y - (H_shared @ Beta_global @ U_global if Beta_global is not None else 0)
            node = self._supervisory_mechanism(X, E_curr, priority_weights_global)
            if node is None: continue

            w, b = node
            self.W_shared.append(w)
            self.b_shared.append(b)
            h_new = expit(X @ w + b)
            H_shared = np.hstack([H_shared, h_new])

            Beta_global = self._solve_beta_sylvester(H_shared, Y, U_global)
            U_global = self._update_U(H_shared @ Beta_global, Y)

        self.logger.info(f"-> 共享特征提取层训练完毕，共提取 {H_shared.shape[1]} 维特征基础。")

        # ==========================================
        # 阶段二 & 三：训练独立双塔 (Independent Towers)
        # ==========================================
        self.logger.info(f"\n[阶段二] 剥离求解空间，进入 Area 独立塔训练...")
        if len(self.area_idx) > 0:
            self.W_area_list, self.b_area_list, self.Beta_area, self.U_area = self._train_tower(
                X, H_shared, Y_area, "Area", area_names
            )

        self.logger.info(f"\n[阶段三] 剥离求解空间，进入 Peak 独立塔训练...")
        if len(self.peak_idx) > 0:
            self.W_peak_list, self.b_peak_list, self.Beta_peak, self.U_peak = self._train_tower(
                X, H_shared, Y_peak, "Peak", peak_names
            )

        self.logger.info("\n双塔模型训练全部完成！")
        self._output_weight_info()

    def _output_weight_info(self):
        """输出模型权重维数与统计信息"""
        self.logger.info("\n" + "=" * 30)
        self.logger.info("双塔模型权重信息汇总")
        self.logger.info("=" * 30)

        self.logger.info(f"1. 共享底层 (Shared Bottom): {len(self.W_shared)} 个通用节点")

        nodes_area = sum([len(g) for g in self.W_area_list])
        self.logger.info(f"2. Area 专家塔: 包含 {len(self.W_area_list)} 个级联组, 共 {nodes_area} 个专属节点")

        nodes_peak = sum([len(g) for g in self.W_peak_list])
        self.logger.info(f"3. Peak 专家塔: 包含 {len(self.W_peak_list)} 个级联组, 共 {nodes_peak} 个专属节点")

        if self.Beta_area is not None:
            self.logger.info(f"\n[Area 塔输出参数]")
            self.logger.info(f"   - Beta 矩阵: {self.Beta_area.shape}")
            self.logger.info(f"   - U 矩阵   : {self.U_area.shape}")

        if self.Beta_peak is not None:
            self.logger.info(f"\n[Peak 塔输出参数]")
            self.logger.info(f"   - Beta 矩阵: {self.Beta_peak.shape}")
            self.logger.info(f"   - U 矩阵   : {self.U_peak.shape}")
        self.logger.info("=" * 30 + "\n")

    def predict(self, X):
        N = X.shape[0]

        # 1. 共享层前向传播
        H_shared = np.empty((N, 0))
        if len(self.W_shared) > 0:
            shared_out = [expit(X @ self.W_shared[j] + self.b_shared[j]) for j in range(len(self.W_shared))]
            H_shared = np.hstack(shared_out)

        # 2. Area 塔前向传播
        H_area = H_shared.copy()
        for n in range(len(self.W_area_list)):
            X_cas = np.hstack([X, H_area])
            current_out = [expit(X_cas @ self.W_area_list[n][j] + self.b_area_list[n][j]) for j in
                           range(len(self.W_area_list[n]))]
            H_area = np.hstack([H_area, np.hstack(current_out)])
        Y_pred_area = (H_area @ self.Beta_area) @ self.U_area if self.Beta_area is not None else np.zeros(
            (N, len(self.area_idx)))

        # 3. Peak 塔前向传播
        H_peak = H_shared.copy()
        for n in range(len(self.W_peak_list)):
            X_cas = np.hstack([X, H_peak])
            current_out = [expit(X_cas @ self.W_peak_list[n][j] + self.b_peak_list[n][j]) for j in
                           range(len(self.W_peak_list[n]))]
            H_peak = np.hstack([H_peak, np.hstack(current_out)])
        Y_pred_peak = (H_peak @ self.Beta_peak) @ self.U_peak if self.Beta_peak is not None else np.zeros(
            (N, len(self.peak_idx)))

        # 4. 根据原始 targets 索引拼接结果
        Y_pred = np.zeros((N, len(self.targets)))
        if len(self.area_idx) > 0:
            Y_pred[:, self.area_idx] = Y_pred_area
        if len(self.peak_idx) > 0:
            Y_pred[:, self.peak_idx] = Y_pred_peak

        return Y_pred