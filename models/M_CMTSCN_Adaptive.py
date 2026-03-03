import numpy as np
import pandas as pd
from scipy.linalg import solve_sylvester
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings

warnings.filterwarnings('ignore')


# ==========================================
# 创新模型：M-CMTSCN-Dynamic (动态权重级联网络)
# ==========================================

class M_CMTSCN_Dynamic:
    """
    创新点：
    1. 动态误差增益 (DEGW)：自动计算各目标实时残差，动态调整节点选择权重。
    2. 增强型级联：融合了 M-CBSCN 的深度特征提取与 MTSCN 的目标关联。
    """

    def __init__(self, M=2, L_n=20, T_max=50, lam=0.03125, lambda_1=1e-4, lambda_2=0.5, r=0.99):
        self.M = M
        self.L_n = L_n
        self.T_max = T_max
        self.lam = lam
        self.lambda_1 = lambda_1
        self.lambda_2 = lambda_2
        self.r = r

        self.W_list = []
        self.b_list = []
        self.Beta = None
        self.U = None
        self.current_target_weights = None  # 动态生成的权重

    def _sparse_coding(self, K):
        T_max = K.shape[1]
        Z = np.eye(T_max)
        kappa = 1e-8
        for _ in range(10):
            row_norms = np.linalg.norm(Z, axis=1)
            Theta = np.diag(1.0 / (row_norms + kappa))
            Z = np.linalg.pinv(K.T @ K + self.lam * Theta) @ (K.T @ K)
        return Z

    def _update_U(self, H_beta, T, max_iter=10):
        m = T.shape[1]
        U_curr = np.eye(m) if self.U is None else self.U
        HB_T_HB = H_beta.T @ H_beta
        HB_T_T = H_beta.T @ T
        eps = 1e-8
        for _ in range(max_iter):
            diags = [1.0 / (2.0 * np.sqrt(np.sum(U_curr[i, :] ** 2) + eps)) for i in range(m)]
            D = np.diag(diags)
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

    def _supervisory_mechanism(self, X_input, E_prev):
        d, m = X_input.shape[1], E_prev.shape[1]

        # 核心创新：计算动态权重。误差越大，该目标在配置节点时权重越高。
        if self.current_target_weights is None:
            self.current_target_weights = np.ones(m)

        Z_init = np.random.uniform(-1, 1, (d, self.T_max))
        K = X_input @ Z_init
        Z_star = self._sparse_coding(K)
        W_candidates = Z_init @ Z_star
        b_candidates = np.random.uniform(-1, 1, self.T_max)

        best_node, max_xi = None, -np.inf
        for i in range(self.T_max):
            w, b = W_candidates[:, [i]], b_candidates[i]
            h = expit(X_input @ w + b)
            h_norm = h.T @ h
            xi_sum = 0
            for q in range(m):
                e_q = E_prev[:, [q]]
                # 动态权重 xi_sum = sum(weight_q * individual_xi_q)
                individual_xi = (e_q.T @ h) ** 2 / (h_norm + 1e-9) - (1 - self.r) * (e_q.T @ e_q)
                xi_sum += self.current_target_weights[q] * individual_xi

            if xi_sum > max_xi:
                max_xi, best_node = xi_sum, (w, b)
        return best_node

    def fit(self, X, Y):
        N, m = Y.shape
        H_all = np.empty((N, 0))
        self.U = np.eye(m)
        L_total = self.M * self.L_n

        print(f"训练开始 (M={self.M}, L_n={self.L_n})...")
        L = 0
        for n in range(self.M):
            X_cascade = np.hstack([X, H_all]) if n > 0 else X
            print(f"-> 正在训练级联组 {n + 1}/{self.M}...")

            W_group, b_group = [], []
            for j in range(self.L_n):
                # 更新动态权重：计算当前各目标的 RMSE 作为权重基础
                if L > 0:
                    current_error = Y - (H_all @ self.Beta @ self.U)
                    rmse_per_target = np.sqrt(np.mean(current_error ** 2, axis=0))
                    # 归一化权重，重点关注 RMSE 大的目标
                    self.current_target_weights = rmse_per_target / (np.sum(rmse_per_target) + 1e-9) * m

                E_curr = Y - (H_all @ self.Beta @ self.U if self.Beta is not None else 0)
                node = self._supervisory_mechanism(X_cascade, E_curr)
                if node is None: continue

                w, b = node
                W_group.append(w);
                b_group.append(b)
                h_new = expit(X_cascade @ w + b)
                H_all = np.hstack([H_all, h_new])
                L += 1

                for _ in range(3):
                    self.Beta = self._solve_beta_sylvester(H_all, Y, self.U)
                    self.U = self._update_U(H_all @ self.Beta, Y)

                if L % 10 == 0: print(f"   已添加节点: {L}/{L_total}")
            self.W_list.append(W_group);
            self.b_list.append(b_group)

    def predict(self, X):
        N = X.shape[0]
        H_predict = np.empty((N, 0))
        for n in range(self.M):
            X_cas = np.hstack([X, H_predict]) if n > 0 else X
            current_out = [expit(X_cas @ self.W_list[n][j] + self.b_list[n][j]) for j in range(len(self.W_list[n]))]
            H_predict = np.hstack([H_predict, np.hstack(current_out)])
        return (H_predict @ self.Beta) @ self.U


# ==========================================
# 数据处理与实验
# ==========================================

def run_experiment():
    df = pd.read_csv(r"D:\DeepLearning\Datasets\Merak\HS_unit_dataset_1216.csv")
    targets = [f"metal{i}_{t}" for i in range(1, 7) for t in ["Area", "Peak"]]

    # ------------------------------------------
    # 策略：弃用 Log1p，改为 物理组合特征 + 纯标准化
    # ------------------------------------------
    df['total_size'] = df['unit_height'] * df['unit_width']
    df['density'] = df['Iload'] / (df['total_size'] + 1e-6)

    X_raw = df.drop(columns=['Case_Path', 'Unit_Name'] + targets).apply(pd.to_numeric, errors='coerce').fillna(0)
    y_raw = df[targets]  # 不进行对数处理

    X_train, X_test, y_train, y_test = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42)

    sc_x, sc_y = StandardScaler(), StandardScaler()
    X_train_s = sc_x.fit_transform(X_train)
    X_test_s = sc_x.transform(X_test)
    y_train_s = sc_y.fit_transform(y_train)

    # 训练配置
    model = M_CMTSCN_Dynamic(
        M=3, L_n=100, T_max=100,
        lambda_1=1e-4,  # 放开正则化
        lambda_2=0.1,  # 给目标独立学习的空间，不要过度关联
        r=0.98
    )
    model.fit(X_train_s, y_train_s)

    # 评估
    y_test_pred_s = model.predict(X_test_s)
    y_test_pred = sc_y.inverse_transform(y_test_pred_s)

    print("\n" + "=" * 30 + "\n最终评估结果 (回归原始尺度)\n" + "=" * 30)
    print(f"平均 R2: {r2_score(y_test, y_test_pred):.4f}")

    r2_det = r2_score(y_test, y_test_pred, multioutput='raw_values')
    for name, score in zip(targets, r2_det):
        print(f"  {name:15s}: {score:.4f}")


if __name__ == "__main__":
    run_experiment()