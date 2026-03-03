import pandas as pd
import joblib
import os
import warnings
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 忽略数值计算警告
warnings.filterwarnings('ignore')

# 确保能找到对应的自定义模型类
from models.M_CMTSCN_Final import M_CMTSCN_Final
from models.MCBSCN import MCBSCN
from models.MTSCN import MTSCN


def run_inference(data_path, model_path, output_path):
    """
    加载已保存的模型，对新数据进行预测并输出。
    """
    print("=" * 40)
    print("1. 加载模型与预处理组件...")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"找不到模型文件: {model_path}")

    save_dict = joblib.load(model_path)
    model = save_dict['model']
    sc_x = save_dict['scaler_x']
    sc_y = save_dict['scaler_y']
    targets = save_dict['target_names']
    print(f"✅ 成功加载模型，目标维度数: {len(targets)}")

    print(f"2. 加载待预测数据: {data_path}")
    df = pd.read_csv(data_path)
    from sklearn.model_selection import train_test_split
    _, df_test = train_test_split(df, test_size=0.2, random_state=42)
    df = df_test  # 只保留那 20% 的测试集用于推理验证

    # 备份ID列（如果有），方便最后拼接在一起输出
    identifiers = pd.DataFrame()
    for col in ['Case_Path', 'Unit_Name']:
        if col in df.columns:
            identifiers[col] = df[col]

    print("3. 进行数据预处理...")
    # 简单的特征工程，需要和训练时保持一致
    if 'unit_height' in df.columns and 'unit_width' in df.columns:
        df['unit_area'] = df['unit_height'] * df['unit_width']

    # 过滤特征列：剔除 ID 列以及目标列
    ignore_cols = ['Case_Path', 'Unit_Name'] + targets
    feature_cols = [c for c in df.columns if c not in ignore_cols]

    # 提取特征并转换数值类型
    X_raw = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0)

    # 获取真实标签（如果预测集里包含这些列的话，用于评估指标）
    has_true_labels = all([t in df.columns for t in targets])
    if has_true_labels:
        y_true = df[targets].apply(pd.to_numeric, errors='coerce').fillna(0).values
    else:
        y_true = None

    # 提取模型期望的特征数
    if hasattr(sc_x, 'n_features_in_'):
        expected_dim = int(sc_x.n_features_in_)
    else:
        expected_dim = int(sc_x.mean_.shape)

    # 提取当前数据的特征数（绝对确保只取列数，并转为 int）
    current_dim = X_raw.shape[1]

    if current_dim != expected_dim:
        raise ValueError(f"特征维度不匹配！模型期望 {expected_dim} 个特征，当前数据提供了 {current_dim} 个。")

    # 标准化特征数据
    X_scaled = sc_x.transform(X_raw)

    print("4. 模型预测中...")
    y_pred_scaled = model.predict(X_scaled)

    # 将预测结果反标准化，得到真实的量纲
    y_pred_real = sc_y.inverse_transform(y_pred_scaled)

    # 如果有真实标签，计算并打印评估指标（满足你的格式要求）
    if y_true is not None:
        r2 = r2_score(y_true, y_pred_real, multioutput='uniform_average')
        rmse = np.sqrt(mean_squared_error(y_true, y_pred_real))
        mae = mean_absolute_error(y_true, y_pred_real)

        print("\n[Testing Set Metrics]")
        print(f"  R2 Score (Avg) : {r2:.4f}")
        print(f"  RMSE           : {rmse:.4f}")
        print(f"  MAE            : {mae:.4f}")
        print("")

        print("[各目标的测试集 R2 详情]")
        r2_det = r2_score(y_true, y_pred_real, multioutput='raw_values')
        for name, score in zip(targets, r2_det):
            print(f"  {name:15s}: {score:.4f}")
        print()  # 空一行

    print("5. 整理结果并保存...")
    # 转换成 DataFrame
    result_df = pd.DataFrame(y_pred_real, columns=targets)

    # 将备份的标识符列 (Case_Path, Unit_Name) 拼接到最前面
    if not identifiers.empty:
        result_df = pd.concat([identifiers, result_df], axis=1)

    # # 导出到 CSV
    # result_df.to_csv(output_path, index=False)
    # print(f"✅ 预测完成！结果已保存至: {output_path}")
    # print("=" * 40)


if __name__ == "__main__":
    # 需要根据实际情况修改以下路径
    DATA_PATH = r"D:\DeepLearning\Datasets\Merak\HS_unit_dataset_1216.csv"
    MODEL_PATH = "log/txt_log/logs_2026_3_1/M_CMTSCN_Final_1~5Peak/M_CMTSCN_Final_best_model.pkl"
    OUTPUT_PATH = "./predictions_result.csv"

    # 初始化 logger
    log_dir = "log/txt_log/logs_inference/"
    os.makedirs(log_dir, exist_ok=True)

    # 执行推理
    run_inference(DATA_PATH, MODEL_PATH, OUTPUT_PATH)