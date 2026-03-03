import os
import joblib
import numpy as np
import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from huangzhj.logger import create_logger

# 忽略警告
warnings.filterwarnings('ignore')

# 导入三个模型类
from models.M_CMTSCN_Final import M_CMTSCN_Final
from models.M_CMTSCN_K import M_CMTSCN_K
from models.M_CMTSCN_Hard import M_CMTSCN_Hard
from models.M_CMTSCN_Tower import M_CMTSCN_Tower
from models.M_CMTSCN_Scales import M_CMTSCN_Scales
from models.MCBSCN import MCBSCN
from models.MTSCN import MTSCN


def load_and_preprocess_data(filepath, logger):
    """数据加载与预处理公共逻辑"""
    logger.info(f"正在加载数据: {filepath}")
    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        raise FileNotFoundError(f"找不到文件: {filepath}，请检查路径。")

    # 1. 定义目标列
    targets = [f"metal{i}_{t}" for i in range(1, 6) for t in ["Area", "Peak"]]
    # targets = [f"metal{i}_{t}" for i in range(1, 6) for t in ["Area"]]
    actual_targets = [col for col in targets if col in df.columns]

    if len(actual_targets) < 12:
        logger.info(f"警告: 部分目标列未找到，仅使用找到的列: {actual_targets}")

    # 2. 简单的特征工程
    if 'unit_height' in df.columns and 'unit_width' in df.columns:
        df['unit_area'] = df['unit_height'] * df['unit_width']

    # 3. 提取特征和目标
    ignore_cols = ['Case_Path', 'Unit_Name'] + actual_targets
    feature_cols = [c for c in df.columns if c not in ignore_cols]

    X_raw = df[feature_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    y_raw = df[actual_targets].apply(pd.to_numeric, errors='coerce').fillna(0)

    # 4. 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y_raw, test_size=0.2, random_state=42
    )

    # 5. 数据标准化
    sc_x, sc_y = StandardScaler(), StandardScaler()
    X_train_s = sc_x.fit_transform(X_train)
    X_test_s = sc_x.transform(X_test)
    y_train_s = sc_y.fit_transform(y_train)
    y_test_s = sc_y.transform(y_test)

    return X_train_s, X_test_s, y_train, y_test, y_train_s, y_test_s, sc_x, sc_y, actual_targets


def print_metrics(y_true, y_pred, dataset_name, logger):
    """统一的模型评估与打印逻辑"""
    r2 = r2_score(y_true, y_pred, multioutput='uniform_average')
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)

    logger.info(f"\n[{dataset_name} Set Metrics]")
    logger.info(f"  R2 Score (Avg) : {r2:.4f}")
    logger.info(f"  RMSE           : {rmse:.4f}")
    logger.info(f"  MAE            : {mae:.4f}")


def run_main():
    # 1. 基础配置
    filepath = r"D:\DeepLearning\Datasets\Merak\HS_unit_dataset_1216.csv"

    # 可选项: "M_CMTSCN_Final", "MCBSCN", "MTSCN"
    MODEL_CHOICE = "M_CMTSCN_Scales"

    # 设置log路径名
    log_path = ('logs_2026_3_3/{0}_1~5AreaPeak'.format(MODEL_CHOICE))
    logger = create_logger('log/txt_log/' + log_path)

    # 模型保存路径设置
    save_path = os.path.join('log/txt_log/' + log_path, f"{MODEL_CHOICE}_best_model.pkl")

    # 2. 加载数据
    X_train_s, X_test_s, y_train, y_test, y_train_s, y_test_s, sc_x, sc_y, targets = load_and_preprocess_data(filepath,logger)

    # 3. 模型超参数配置与初始化
    logger.info("\n" + "=" * 40)
    logger.info(f"开始训练模型: {MODEL_CHOICE}")

    # 使用字典提取超参数，便于记录与传递
    if MODEL_CHOICE == "M_CMTSCN_Final":
        hyperparams = {
            'M': 2,
            'L_n': 200,
            'T_max': 200,
            'lambda_1': 1e-5,
            'lambda_2': 0.01,
            'r': 0.98,
            'targets': targets,  # 传入目标列名
            'logger': logger  # 传入统一的日志记录器
        }
        model = M_CMTSCN_Final(**hyperparams)

    elif MODEL_CHOICE == "M_CMTSCN_K":
        hyperparams = {
            'M': 2,
            'L_n': 200,
            'T_max': 200,
            'lambda_1': 1e-5,
            'lambda_2': 0.01,
            'r': 0.98,
            'K_groups': 2,  # <--- 新增这行，指定分为几个聚类专家簇
            'targets': targets,
            'logger': logger
        }
        model = M_CMTSCN_K(**hyperparams)

    elif MODEL_CHOICE == "M_CMTSCN_Hard":
        hyperparams = {
            'M': 2,
            'L_n': 200,
            'T_max': 200,
            'lambda_1': 1e-5,
            'lambda_2': 0.01,
            'r': 0.98,
            'targets': targets,
            'logger': logger
        }
        model = M_CMTSCN_Hard(**hyperparams)

    elif MODEL_CHOICE == "M_CMTSCN_Tower":
        hyperparams = {
            'M': 2,
            'L_n': 200,
            'T_max': 200,
            'lambda_1': 1e-5,
            'lambda_2': 0.01,
            'r': 0.98,
            'targets': targets,
            'logger': logger
        }
        model = M_CMTSCN_Tower(**hyperparams)

    elif MODEL_CHOICE == "M_CMTSCN_Scales":
        hyperparams = {
            'M': 2,
            'L_n': 200,
            'T_max': 200,
            'lambda_1': 1e-5,
            'lambda_2': 0.01,
            'r': 0.98,
            'targets': targets,  # 传入目标列名
            'logger': logger  # 传入统一的日志记录器
        }
        model = M_CMTSCN_Scales(**hyperparams)

    elif MODEL_CHOICE == "MCBSCN":
        hyperparams = {'M': 3, 'L_n': 150, 'T_max': 30, 'lam': 2 ** -5, 'alpha': 2 ** -6}
        model = MCBSCN(**hyperparams)

    elif MODEL_CHOICE == "MTSCN":
        hyperparams = {'L_max': 150, 'lambda_1': 0.1, 'lambda_2': 1.0}
        model = MTSCN(**hyperparams)

    else:
        raise ValueError("不支持的模型选择，请检查 MODEL_CHOICE 变量。")

    # 将超参数输出到日志
    logger.info(f"模型超参数配置: {hyperparams}")
    logger.info("=" * 40)

    # 4. 模型训练与预测
    model.fit(X_train_s, y_train_s)

    # 预测并反标准化
    y_train_pred_s = model.predict(X_train_s)
    y_test_pred_s = model.predict(X_test_s)

    y_train_pred = sc_y.inverse_transform(y_train_pred_s)
    y_test_pred = sc_y.inverse_transform(y_test_pred_s)

    # 5. 模型评估与结果输出
    logger.info("\n" + "=" * 40)
    logger.info(f"{MODEL_CHOICE} 评估结果")
    logger.info("=" * 40)

    print_metrics(y_train, y_train_pred, dataset_name="Training", logger=logger)
    print_metrics(y_test, y_test_pred, dataset_name="Testing", logger=logger)

    # 输出各目标维度的 R2 详情
    logger.info("\n[各目标的测试集 R2 详情]")
    r2_det = r2_score(y_test, y_test_pred, multioutput='raw_values')
    for name, score in zip(targets, r2_det):
        logger.info(f"  {name:15s}: {score:.4f}")

    # 6. 保存模型参数与归一化器、以及超参数记录
    logger.info("\n" + "=" * 40)
    logger.info("正在保存模型和数据预处理组件...")

    # 将模型、归一化器、目标列名、以及超参数打包成一个字典保存
    save_dict = {
        'model': model,
        'scaler_x': sc_x,
        'scaler_y': sc_y,
        'target_names': targets,
        'hyperparameters': hyperparams
    }

    joblib.dump(save_dict, save_path)
    logger.info(f"✅ 模型及环境已成功保存至: {save_path}")
    logger.info("=" * 40)

if __name__ == "__main__":
    run_main()