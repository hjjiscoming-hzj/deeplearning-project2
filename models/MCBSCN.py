import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.special import expit
import warnings

# 忽略数值计算中的警告
warnings.filterwarnings('ignore')


# ==========================================
# 1. M-CBSCN 核心类实现
# ==========================================

class MCBSCN:
    """
    Multi-target Cascaded Broad Stochastic Configuration Network (M-CBSCN)
    复现自论文: "Multi-target regression measurement model based on cascaded broad
    stochastic configuration network and its applications" (2026)
    """

    def __init__(self, M=2, L_n=20, T_max=50, lam=0.03125, alpha=1e-6, r=0.999):
        self.M = M  # 隐藏组(Hidden Groups)的数量
        self.L_n = L_n  # 每个组的节点数
        self.T_max = T_max  # 候选节点配置数
        self.lam = lam  # 稀疏编码正则化参数
        self.alpha = alpha  # 输出权重正则化参数
        self.r = r  # 监督机制参数

        self.W_list = []  # 存储每组的输入权重
        self.b_list = []  # 存储每组的偏置
        self.beta = None  # 隐藏层输出权重
        self.beta_hat = None  # 潜在层输出权重

    def _sparse_coding(self, K):
        """阶段 1: 稀疏编码优化随机特征"""
        T_max = K.shape[1]
        Z = np.eye(T_max)
        kappa = 1e-8
        for t in range(10):
            row_norms = np.linalg.norm(Z, axis=1)
            Theta = np.diag(1.0 / (row_norms + kappa))
            try:
                Z = np.linalg.solve(K.T @ K + self.lam * Theta, K.T @ K)
            except np.linalg.LinAlgError:
                Z = np.linalg.pinv(K.T @ K + self.lam * Theta) @ (K.T @ K)
        return Z

    def _supervisory_mechanism(self, X_input, E_prev):
        """配置最优隐藏节点 (监督机制)"""
        d = X_input.shape[1]
        m = E_prev.shape[1]
        best_node = None
        max_xi = -np.inf

        Z_init = np.random.uniform(-1, 1, (d, self.T_max))
        K = X_input @ Z_init
        Z_star = self._sparse_coding(K)
        W_candidates = Z_init @ Z_star
        b_candidates = np.random.uniform(-1, 1, self.T_max)

        for i in range(self.T_max):
            w = W_candidates[:, [i]]
            b = b_candidates[i]
            h = expit(X_input @ w + b)

            xi_sum = 0
            for q in range(m):
                e_q = E_prev[:, [q]]
                inner_prod = (e_q.T @ h) ** 2
                h_norm = h.T @ h
                xi_sum += inner_prod / (h_norm + 1e-9)

            if xi_sum > max_xi:
                max_xi = xi_sum
                best_node = (w, b)
        return best_node

    def _solve_regularized_beta(self, H, Y):
        """求解带组稀疏约束的输出权重"""
        L = H.shape[1]
        m = Y.shape[1]
        try:
            beta = np.linalg.pinv(H) @ Y
        except:
            beta = np.zeros((L, m))

        for _ in range(5):
            row_norms = np.linalg.norm(beta, axis=1)
            Phi = np.diag(1.0 / (row_norms + 1e-8))
            try:
                beta = np.linalg.solve(H.T @ H + self.alpha * Phi, H.T @ Y)
            except np.linalg.LinAlgError:
                beta = np.linalg.pinv(H.T @ H + self.alpha * Phi) @ (H.T @ Y)
        return beta

    def fit(self, X, Y):
        """训练模型"""
        N, d = X.shape
        m = Y.shape[1]
        H_all = np.empty((N, 0))
        E_current = Y.copy()

        for n in range(self.M):
            X_cascade = np.hstack([X, H_all]) if n > 0 else X
            W_group = []
            b_group = []
            for j in range(self.L_n):
                node = self._supervisory_mechanism(X_cascade, E_current)
                if node is None: continue
                w, b = node
                W_group.append(w)
                b_group.append(b)

                h_new = expit(X_cascade @ w + b)
                H_all = np.hstack([H_all, h_new])

                self.beta = self._solve_regularized_beta(H_all, Y)
                Y_hat = H_all @ self.beta
                H_latent = np.hstack([H_all, Y_hat])
                self.beta_hat = self._solve_regularized_beta(H_latent, Y)

                E_current = Y - H_latent @ self.beta_hat

            self.W_list.append(W_group)
            self.b_list.append(b_group)
            print(f"-> 隐藏组 {n + 1}/{self.M} 训练完成. 当前总节点数: {H_all.shape[1]}")

    def predict(self, X):
        """级联预测"""
        N = X.shape[0]
        H_predict = np.empty((N, 0))
        for n in range(self.M):
            X_cascade = np.hstack([X, H_predict]) if n > 0 else X
            W_group = self.W_list[n]
            b_group = self.b_list[n]
            current_group_nodes = []
            for j in range(len(W_group)):
                h = expit(X_cascade @ W_group[j] + b_group[j])
                current_group_nodes.append(h)
            if current_group_nodes:
                H_group_matrix = np.hstack(current_group_nodes)
                H_predict = np.hstack([H_predict, H_group_matrix])

        Y_hat = H_predict @ self.beta
        H_latent = np.hstack([H_predict, Y_hat])
        return H_latent @ self.beta_hat


# ==========================================
# 2. 数据处理与实验主程序
# ==========================================

def run_experiment():
    # 数据加载
    filename = "D:\DeepLearning\Datasets\Merak\HS_unit_dataset_1216.csv"
    df = pd.read_csv(filename)

    # 1. 目标列定义
    target_cols = [f"metal{i}_{t}" for i in range(1, 7) for t in ["Area", "Peak"]]

    # 2. 特征列定义
    X_raw = df.drop(columns=['Case_Path', 'Unit_Name'] + target_cols)
    y_raw = df[target_cols]

    # 3. 划分与标准化
    X_train, X_test, y_train, y_test = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42)

    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)

    # 4. 模型初始化与训练
    model = MCBSCN(M=3, L_n=150, T_max=30, lam=2 ** -5, alpha=2 ** -6)

    print("==============================")
    print("开始 M-CBSCN 模型训练")
    print("==============================")
    model.fit(X_train_scaled, y_train_scaled)

    # 5. 预测
    y_train_pred_scaled = model.predict(X_train_scaled)
    y_test_pred_scaled = model.predict(X_test_scaled)

    y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled)
    y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled)

    # 6. 计算指标
    def calculate_metrics(y_true, y_pred):
        r2 = r2_score(y_true, y_pred, multioutput='uniform_average')
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        return r2, rmse, mae

    train_r2, train_rmse, train_mae = calculate_metrics(y_train, y_train_pred)
    test_r2, test_rmse, test_mae = calculate_metrics(y_test, y_test_pred)

    # 7. 打印格式化输出
    print("\n" + "=" * 30)
    print("模型评估结果")
    print("=" * 30)

    print("\n[Training Set Metrics]")
    print(f"  R2 Score : {train_r2:.4f}")
    print(f"  RMSE     : {train_rmse:.4f}")
    print(f"  MAE      : {train_mae:.4f}")

    print("\n[Testing Set Metrics]")
    print(f"  R2 Score : {test_r2:.4f}")
    print(f"  RMSE     : {test_rmse:.4f}")
    print(f"  MAE      : {test_mae:.4f}")

    print("\n[各目标的测试集 R2 详情]")
    r2_per_target = r2_score(y_test, y_test_pred, multioutput='raw_values')
    for name, score in zip(target_cols, r2_per_target):
        print(f"  {name:15s}: {score:.4f}")


if __name__ == "__main__":
    run_experiment()