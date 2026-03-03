import numpy as np
import pandas as pd
from scipy.linalg import solve_sylvester
from scipy.special import expit
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings

# 忽略数值计算中的警告
warnings.filterwarnings('ignore')


class M_CMTSCN:
    """
    多目标级联广度随机配置网络 (M-CMTSCN)
    核心机制：
    1. 采用级联结构进行深层特征提取 [cite: 234, 236]。
    2. 通过稀疏编码优化输入权重，减少冗余 [cite: 60, 144]。
    3. 利用结构矩阵显式建模目标间的相关性 [cite: 1036, 1173]。
    4. 使用 Sylvester 方程进行交替优化求解 [cite: 1207, 1234]。
    """

    def __init__(self, M=2, L_n=20, T_max=50, lam=0.03125, lambda_1=0.1, lambda_2=1.0, r=0.99):
        self.M = M  # 级联组数
        self.L_n = L_n  # 每组节点数
        self.T_max = T_max  # 随机配置候选节点数
        self.lam = lam  # 稀疏编码正则化参数
        self.lambda_1 = lambda_1  # 输出权重正则化参数
        self.lambda_2 = lambda_2  # 结构矩阵正则化参数
        self.r = r  # 监督机制比例因子

        self.W_list = []  # 存储各层输入权重
        self.b_list = []  # 存储各层偏置
        self.Beta = None  # 输出权重矩阵
        self.U = None  # 结构矩阵

    def _sparse_coding(self, K):
        """优化随机特征矩阵"""
        T_max = K.shape[1]
        Z = np.eye(T_max)
        kappa = 1e-8
        for _ in range(10):
            row_norms = np.linalg.norm(Z, axis=1)
            Theta = np.diag(1.0 / (row_norms + kappa))
            Z = np.linalg.pinv(K.T @ K + self.lam * Theta) @ (K.T @ K)
        return Z

    def _update_U(self, H_beta, T, max_iter=10):
        """迭代更新结构矩阵 U"""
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
        """求解 Sylvester 方程"""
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
        """执行监督筛选机制"""
        d, m = X_input.shape[1], E_prev.shape[1]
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
                xi_q = (e_q.T @ h) ** 2 / (h_norm + 1e-9) - (1 - self.r) * (e_q.T @ e_q)
                xi_sum += xi_q
            if xi_sum > max_xi:
                max_xi, best_node = xi_sum, (w, b)
        return best_node

    def fit(self, X, Y):
        """训练模型"""
        N, m = Y.shape
        H_all = np.empty((N, 0))
        self.U = np.eye(m)
        L_total = self.M * self.L_n

        print(f"开始训练 M-CMTSCN (级联组数: {self.M}, 每组节点: {self.L_n})...")

        L = 0
        for n in range(self.M):
            X_cascade = np.hstack([X, H_all]) if n > 0 else X
            print(f"-> 正在训练第 {n + 1}/{self.M} 个隐藏组...")

            W_group, b_group = [], []
            for j in range(self.L_n):
                E_curr = Y - (H_all @ self.Beta @ self.U if self.Beta is not None else 0)
                node = self._supervisory_mechanism(X_cascade, E_curr)
                if node is None: continue

                w, b = node
                W_group.append(w)
                b_group.append(b)
                h_new = expit(X_cascade @ w + b)
                H_all = np.hstack([H_all, h_new])
                L += 1

                for _ in range(3):
                    self.Beta = self._solve_beta_sylvester(H_all, Y, self.U)
                    self.U = self._update_U(H_all @ self.Beta, Y)

                if L % 10 == 0:
                    print(f"   [进度] 已添加节点: {L}/{L_total}")

            self.W_list.append(W_group)
            self.b_list.append(b_group)
        print("训练完成。")

    def predict(self, X):
        """执行级联预测"""
        N = X.shape[0]
        H_predict = np.empty((N, 0))
        for n in range(self.M):
            X_cas = np.hstack([X, H_predict]) if n > 0 else X
            current_group_out = [expit(X_cas @ self.W_list[n][j] + self.b_list[n][j])
                                 for j in range(len(self.W_list[n]))]
            H_predict = np.hstack([H_predict, np.hstack(current_group_out)])
        return (H_predict @ self.Beta) @ self.U


def run_experiment():
    filename = r"D:\DeepLearning\Datasets\Merak\HS_unit_dataset_1216.csv"
    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print("错误: 找不到数据集文件。")
        return

    target_cols = [f"metal{i}_{t}" for i in range(1, 7) for t in ["Area", "Peak"]]
    X_raw = df.drop(columns=['Case_Path', 'Unit_Name'] + target_cols).apply(pd.to_numeric, errors='coerce').fillna(0)
    y_raw = df[target_cols].apply(pd.to_numeric, errors='coerce').fillna(0)

    X_train, X_test, y_train, y_test = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42)

    sc_x, sc_y = StandardScaler(), StandardScaler()
    X_train_s = sc_x.fit_transform(X_train)
    X_test_s = sc_x.transform(X_test)
    y_train_s = sc_y.fit_transform(y_train)
    # model = M_CMTSCN(M=4, L_n=100, T_max=50, lambda_1=0.1, lambda_2=1.0)
    model = M_CMTSCN(
        M=4,  # 增加一级级联
        L_n=100,  # 适当减小单层节点数
        T_max=100,  # 增加候选节点搜索范围
        lam=2 ** -5,  # 保持稀疏编码强度
        lambda_1=2 ** -6,  # 降低 Beta 正则化，提升拟合深度
        lambda_2=10.0,  # 加强目标间相关性建模
        r=0.95  # 稍微放松监督约束
    )
    model.fit(X_train_s, y_train_s)

    y_train_pred_s = model.predict(X_train_s)
    y_test_pred_s = model.predict(X_test_s)
    y_train_pred = sc_y.inverse_transform(y_train_pred_s)
    y_test_pred = sc_y.inverse_transform(y_test_pred_s)

    def print_metrics(y_true, y_pred, name):
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        print(f"\n[{name} Set Metrics]")
        print(f"  R2 Score : {r2:.4f}")
        print(f"  RMSE     : {rmse:.4f}")
        print(f"  MAE      : {mae:.4f}")

    print("\n" + "=" * 30)
    print("模型评估结果")
    print("=" * 30)

    print_metrics(y_train, y_train_pred, "Training")
    print_metrics(y_test, y_test_pred, "Testing")

    print("\n[各目标的测试集 R2 详情]")
    r2_per_target = r2_score(y_test, y_test_pred, multioutput='raw_values')
    for name, score in zip(target_cols, r2_per_target):
        print(f"  {name:15s}: {score:.4f}")


if __name__ == "__main__":
    run_experiment()