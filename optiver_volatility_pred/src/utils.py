import os
import logging
import random
import numpy as np
import torch

SAMPLE_RATIO = 0.3
MAX_STOCK_NUM = 3
SEQ_LEN = 20
RANDOM_SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"

def init_project():
    for dir_name in ["./logs", "./models", "./plots", "./data/processed"]:
        os.makedirs(dir_name, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(filename)s:%(lineno)d - %(message)s",
        handlers=[
            logging.FileHandler("./logs/train.log", encoding="utf-8"),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger("OptiverVolatilityPred")
    logger.info(f"项目初始化完成，使用设备：{DEVICE}")
    return logger

def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except:
        pass
    os.environ["PYTHONHASHSEED"] = str(seed)

def calculate_pearson_score(y_true, y_pred):
    if len(y_true) < 2 or np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return 0.0
    return np.corrcoef(y_true, y_pred)[0, 1]

def load_lgb_model(model_path="./models/lgb_model.txt"):
    import lightgbm as lgb
    if os.path.exists(model_path):
        return lgb.Booster(model_file=model_path)
    else:
        raise FileNotFoundError(f"LightGBM模型文件不存在：{model_path}")

def load_lstm_model(input_dim, model_path="./models/lstm_model_best.pth",
                   hidden_dim=128, n_heads=8, n_layers=3):
    from src.models import BiLSTMAttention
    model = BiLSTMAttention(input_dim=input_dim, hidden_dim=hidden_dim,
                           n_heads=n_heads, n_layers=n_layers)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        model.to(DEVICE)
        return model
    else:
        raise FileNotFoundError(f"LSTM模型文件不存在：{model_path}")