import numpy as np
import pandas as pd
from scipy.linalg import solve_sylvester
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings

# 忽略一些线性代数计算中的警告（如条件数过大）
warnings.filterwarnings('ignore')


class MTSCN:
    """
    多目标随机配置网络 (Multitarget Stochastic Configuration Network)
    基于论文: Multitarget Stochastic Configuration Network and Applications
    """

    def __init__(self, L_max=100, lambda_1=1.0, lambda_2=10.0, r_start=0.9, tol=1e-6):
        self.L_max = L_max  # 最大隐含层节点数
        self.lambda_1 = lambda_1  # Beta 的正则化参数
        self.lambda_2 = lambda_2  # U 的正则化参数
        self.r = r_start  # 监督机制中的 r 参数
        self.tol = tol  # 收敛阈值
        self.W = None  # 输入权重
        self.b = None  # 隐含层偏置
        self.Beta = None  # 输出权重
        self.U = None  # 结构矩阵 (捕捉目标间相关性)

    def _activation(self, x):
        """Sigmoid 激活函数"""
        return 1.0 / (1.0 + np.exp(-x))

    def _compute_H(self, X, W, b):
        """计算隐含层输出矩阵 H"""
        # X: (N, d), W: (d, L), b: (L,)
        V = np.dot(X, W) + b
        return self._activation(V)

    def _update_U(self, H_beta, T, max_iter=20):
        """
        论文 Algorithm 1: 迭代计算结构矩阵 U
        """
        m = T.shape[1]
        U_curr = np.eye(m) if self.U is None else self.U

        HB_T_HB = np.dot(H_beta.T, H_beta)  # (m, m)
        HB_T_T = np.dot(H_beta.T, T)  # (m, m)

        epsilon = 1e-8  # 防止分母为0

        for t in range(max_iter):
            # 计算对角矩阵 D (基于 L2,1 范数)
            diags = []
            for i in range(m):
                u_row_norm = np.sqrt(np.sum(U_curr[i, :] ** 2) + epsilon)
                diags.append(1.0 / (2.0 * u_row_norm))
            D = np.diag(diags)

            # 更新 U
            try:
                inv_term = np.linalg.inv(HB_T_HB + self.lambda_2 * D)
            except np.linalg.LinAlgError:
                inv_term = np.linalg.pinv(HB_T_HB + self.lambda_2 * D)

            U_next = np.dot(inv_term, HB_T_T)

            # 检查收敛性
            if np.linalg.norm(U_next - U_curr) < 1e-5:
                U_curr = U_next
                break
            U_curr = U_next

        return U_curr

    def _solve_beta_sylvester(self, H, T, U):
        """
        利用 Sylvester 方程求解 Beta
        方程形式: A*Beta + Beta*B = C
        """
        HTH = np.dot(H.T, H)

        # 为了数值稳定性，使用伪逆
        try:
            HTH_inv = np.linalg.inv(HTH)
        except np.linalg.LinAlgError:
            HTH_inv = np.linalg.pinv(HTH)

        # 构造 Sylvester 方程的系数矩阵
        A = self.lambda_1 * HTH_inv
        B = np.dot(U, U.T)
        HTT = np.dot(H.T, T)
        C = np.dot(np.dot(HTH_inv, HTT), U.T)

        # 求解 Sylvester 方程
        try:
            Beta = solve_sylvester(A, B, C)
        except Exception as e:
            # 如果求解失败，回退到近似解
            Beta = np.dot(np.dot(HTH_inv, HTT), np.linalg.pinv(U))

        return Beta

    def fit(self, X, T, T_max=20):
        """
        训练主循环 (Algorithm 2)
        X: 训练特征 (Standardized)
        T: 训练目标 (Standardized)
        T_max: SCN随机配置的最大尝试次数
        """
        N, d = X.shape
        m = T.shape[1]

        # 初始化
        self.W = np.zeros((d, 0))
        self.b = np.zeros((0,))
        self.Beta = np.zeros((0, m))
        self.U = np.eye(m)

        e_0 = T.copy()  # 初始残差

        L = 0
        print(f"开始训练 MTSCN (L_max={self.L_max})...")

        while L < self.L_max:
            # --- Phase 1: SCN 节点构造 (随机配置 + 监督筛选) ---
            best_w = None
            best_b = None
            max_xi = -np.inf

            # 候选的权重范围 lambda
            lambdas = [0.5, 1, 5, 10, 30, 50, 100]
            found_node = False

            # 计算当前残差
            if L == 0:
                E_prev = T
            else:
                H_curr = self._compute_H(X, self.W, self.b)
                E_prev = T - np.dot(np.dot(H_curr, self.Beta), self.U)

            # 随机搜索满足监督机制的节点
            for lam in lambdas:
                for _ in range(T_max):
                    w_cand = np.random.uniform(-lam, lam, (d, 1))
                    b_cand = np.random.uniform(-lam, lam)

                    v_cand = np.dot(X, w_cand) + b_cand
                    h_cand = self._activation(v_cand)

                    # 简化的监督机制判断
                    xi_sum = 0
                    valid_node = True
                    h_norm_sq = np.dot(h_cand.T, h_cand)

                    for q in range(m):
                        e_q = E_prev[:, q:q + 1]
                        eh_inner = np.dot(e_q.T, h_cand)
                        e_norm_sq = np.dot(e_q.T, e_q)

                        # 不等式约束: (e*h)^2 / (h*h) - (1-r)*e*e >= 0
                        xi_q = (eh_inner ** 2) / h_norm_sq - (1 - self.r) * e_norm_sq
                        if xi_q < 0:
                            valid_node = False
                        xi_sum += xi_q

                    if valid_node and xi_sum > max_xi:
                        max_xi = xi_sum
                        best_w = w_cand
                        best_b = b_cand
                        found_node = True

                if found_node:
                    break

            if not found_node:
                # 如果没找到节点，稍微放宽 r 约束
                self.r = min(0.9999, self.r + 0.05)
                continue

            # 添加节点
            self.W = np.hstack((self.W, best_w))
            self.b = np.append(self.b, best_b)
            L += 1

            # --- Phase 2: 交替优化 Beta 和 U ---
            H_new = self._compute_H(X, self.W, self.b)

            # 交替迭代几次以稳定 Beta 和 U
            I_max = 5
            for k in range(I_max):
                self.Beta = self._solve_beta_sylvester(H_new, T, self.U)
                H_beta = np.dot(H_new, self.Beta)
                self.U = self._update_U(H_beta, T)

            if L % 10 == 0:
                print(f"已添加节点: {L}/{self.L_max}")

    def predict(self, X):
        """预测函数 Y = H * Beta * U"""
        H = self._compute_H(X, self.W, self.b)
        return np.dot(np.dot(H, self.Beta), self.U)


# ==========================================
# 2. 数据加载与处理流程
# ==========================================

def run_experiment():
    # 1. 读取数据
    filename = "D:\DeepLearning\Datasets\Merak\HS_unit_dataset_1216.csv"  # 请确保文件在当前目录下
    try:
        df = pd.read_csv(filename)
    except FileNotFoundError:
        print(f"错误: 找不到文件 {filename}，请确保文件路径正确。")
        return

    print("数据加载成功，形状:", df.shape)

    # 2. 定义目标列 (Metal1~6 的 Area 和 Peak)
    # 根据用户描述构建目标列名
    target_names = []
    for i in range(1, 7):
        target_names.append(f"metal{i}_Area")
        target_names.append(f"metal{i}_Peak")

    # 确保这些列存在于 DataFrame 中
    actual_targets = [col for col in target_names if col in df.columns]
    if len(actual_targets) < 12:
        print("警告: 部分目标列未找到，仅使用找到的列:", actual_targets)

    # 3. 定义特征列
    # 忽略 'Case_Path' 和目标列，忽略可能的非数值ID列如 'Unit_Name'
    ignore_cols = ['Case_Path', 'Unit_Name'] + actual_targets
    feature_cols = [c for c in df.columns if c not in ignore_cols]

    X_raw = df[feature_cols]
    y_raw = df[actual_targets]

    # 简单清洗：转为数值型，填充缺失值
    X_raw = X_raw.apply(pd.to_numeric, errors='coerce').fillna(0)
    y_raw = y_raw.apply(pd.to_numeric, errors='coerce').fillna(0)

    # 4. 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y_raw, test_size=0.2, random_state=42
    )

    # 5. 数据标准化 (重要：神经网络对数据尺度敏感)
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(y_train)
    y_test_scaled = scaler_y.transform(y_test)

    # 6. 初始化并训练模型
    # L_max: 隐含节点数，lambda_1/2: 正则化参数，可根据需要调整
    model = MTSCN(L_max=50, lambda_1=0.1, lambda_2=1.0)
    model.fit(X_train_scaled, y_train_scaled)

    # 7. 预测
    y_train_pred_scaled = model.predict(X_train_scaled)
    y_test_pred_scaled = model.predict(X_test_scaled)

    # 反标准化回原始尺度
    y_train_pred = scaler_y.inverse_transform(y_train_pred_scaled)
    y_test_pred = scaler_y.inverse_transform(y_test_pred_scaled)

    # 8. 计算评估指标 (R2, RMSE, MAE)
    def print_metrics(y_true, y_pred, name):
        r2 = r2_score(y_true, y_pred)  # 平均 R2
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

    # 打印每个目标的详细测试 R2
    print("\n[各目标的测试集 R2 详情]")
    r2_per_target = r2_score(y_test, y_test_pred, multioutput='raw_values')
    for name, score in zip(actual_targets, r2_per_target):
        print(f"  {name:15s}: {score:.4f}")


if __name__ == "__main__":
    run_experiment()