import os
import gc
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
# 关键修复：导入train_test_split
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# 初始化日志和随机种子
from src.utils import init_project, set_seed

logger = init_project()
set_seed()

# 导入核心类
from src.data_processor import OptiverDataProcessor
from src.trainer import OptiverTrainer
from src.evaluator import ModelEvaluator


def main(force_retrain=False):
    """主训练流程（修复所有兼容性问题）"""
    try:
        # ========== 数据处理阶段 ==========
        logger.info("========== 数据处理阶段（5支股票）==========")
        processed_dir = Path("./data/processed")

        # 检查是否已有处理好的数据
        if not force_retrain and processed_dir.exists() and \
                len(list(processed_dir.glob("*.npy"))) >= 4:
            logger.info("加载已处理的数据集...")
            X_lgb = np.load(processed_dir / "X_lgb.npy")
            y_lgb = np.load(processed_dir / "y_lgb.npy")
            X_lstm = np.load(processed_dir / "X_lstm.npy")
            y_lstm = np.load(processed_dir / "y_lstm.npy")
            df_lgb = None
        else:
            # 重新处理数据
            processor = OptiverDataProcessor(
                raw_data_path="./data/raw",
                window_size=600,
                seq_len=20  # 匹配LSTM序列长度
            )
            processed_data = processor.process_all()

            # 正确解包数据
            if isinstance(processed_data['lgb'], tuple):
                if len(processed_data['lgb']) == 3:
                    X_lgb, y_lgb, df_lgb = processed_data['lgb']
                elif len(processed_data['lgb']) == 2:
                    X_lgb, y_lgb = processed_data['lgb']
                    df_lgb = None
            else:
                raise ValueError(f"不支持的lgb数据格式: {type(processed_data['lgb'])}")

            X_lstm, y_lstm = processed_data['lstm']

            # 保存处理后的数据
            np.save(processed_dir / "X_lgb.npy", X_lgb)
            np.save(processed_dir / "y_lgb.npy", y_lgb)
            if len(X_lstm) > 0:
                np.save(processed_dir / "X_lstm.npy", X_lstm)
                np.save(processed_dir / "y_lstm.npy", y_lstm)

            logger.info("已保存处理后的数据集至 ./data/processed/")

        # 打印数据形状
        logger.info(f"LightGBM数据形状：X={X_lgb.shape}, y={y_lgb.shape}")
        if len(X_lstm) > 0:
            logger.info(f"LSTM数据形状：X={X_lstm.shape}, y={y_lstm.shape}")

        # ========== 模型训练阶段 ==========
        logger.info("========== 模型训练阶段 ==========")
        trainer = OptiverTrainer(model_dir="./models")
        trainer.set_logger(logger)

        # 训练LightGBM
        logger.info("开始训练LightGBM模型...")
        lgb_metrics = trainer.train_lgb(X_lgb, y_lgb, df_lgb)

        # 训练LSTM（如果有有效数据）
        lstm_metrics = None
        if len(X_lstm) > 0 and len(y_lstm) > 0 and X_lstm.shape[0] > 100:
            logger.info("\n开始训练LSTM模型...")
            lstm_metrics = trainer.train_lstm(X_lstm, y_lstm)
        else:
            logger.warning("LSTM数据量不足，跳过LSTM训练")

        # ========== 模型评估阶段 ==========
        logger.info("\n========== 模型评估阶段 ==========")
        evaluator = ModelEvaluator(logger)

        # 划分测试集用于评估
        _, X_test_lgb, _, y_test_lgb = train_test_split(X_lgb, y_lgb, test_size=0.2, random_state=42)
        test_size = int(0.2 * len(X_lstm)) if len(X_lstm) > 0 else 0
        X_test_lstm = X_lstm[-test_size:] if test_size > 0 else np.array([])
        y_test_lstm = y_lstm[-test_size:] if test_size > 0 else np.array([])

        # 执行评估
        eval_metrics = evaluator.evaluate_all(X_test_lgb, y_test_lgb, X_test_lstm, y_test_lstm)

        # ========== 结果汇总 ==========
        logger.info("\n========== 训练完成 ==========")
        logger.info("LightGBM训练结果：")
        logger.info(f"  训练集MAE: {lgb_metrics['train_mae']:.6f}, R2: {lgb_metrics['train_r2']:.4f}")
        logger.info(f"  验证集MAE: {lgb_metrics['val_mae']:.6f}, R2: {lgb_metrics['val_r2']:.4f}")

        if lstm_metrics:
            logger.info("LSTM训练结果：")
            logger.info(f"  训练集MAE: {lstm_metrics['train_mae']:.6f}, R2: {lstm_metrics['train_r2']:.4f}")
            logger.info(f"  验证集MAE: {lstm_metrics['val_mae']:.6f}, R2: {lstm_metrics['val_r2']:.4f}")

        logger.info("\n所有模型已保存至 ./models/ 目录")
        logger.info("训练日志已保存至 ./logs/train.log")

    except Exception as e:
        logger.error(f"训练失败：{str(e)}", exc_info=True)
        raise e


if __name__ == "__main__":
    # 强制重新训练（包括数据处理和模型训练）
    main(force_retrain=True)