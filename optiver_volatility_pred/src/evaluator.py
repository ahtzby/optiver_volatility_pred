import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class BiLSTMAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, n_heads=2, n_layers=1, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim

        self.lstm = nn.LSTM(
            input_dim, hidden_dim, num_layers=n_layers,
            bidirectional=True, batch_first=True, dropout=dropout if n_layers > 1 else 0
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim * 2, num_heads=n_heads,
            dropout=dropout, batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)

        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)

        out = attn_out[:, -1, :]

        out = self.fc(out)

        return out.squeeze(-1), attn_out

def load_lgb_model(model_path):
    if os.path.exists(model_path):
        try:
            booster = lgb.Booster(model_file=model_path)
            return booster
        except:
            import joblib
            return joblib.load(model_path)
    else:
        raise FileNotFoundError(f"LightGBM模型文件不存在: {model_path}")

def load_lstm_model(input_dim, model_path, hidden_dim=32, n_heads=2, n_layers=1):
    model = BiLSTMAttention(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        n_heads=n_heads,
        n_layers=n_layers
    ).to(DEVICE)

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=DEVICE)
        model.load_state_dict(checkpoint, strict=False)
        model.eval()
        return model
    else:
        raise FileNotFoundError(f"LSTM模型文件不存在: {model_path}")

def calculate_pearson_score(y_true, y_pred):
    if len(y_true) < 2 or np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return 0.0
    return np.corrcoef(y_true, y_pred)[0, 1]

class ModelEvaluator:
    def __init__(self, logger):
        self.logger = logger
        self.lgb_model = None
        self.lstm_model = None

        self._load_models()

    def _load_models(self):
        try:
            self.lgb_model = load_lgb_model("./models/lgb_model.txt")
            self.logger.info("LightGBM模型加载完成")
        except Exception as e:
            try:
                self.lgb_model = load_lgb_model("./models/lgb_model.pkl")
                self.logger.info("LightGBM模型(pkl格式)加载完成")
            except:
                self.logger.warning(f"LightGBM模型加载失败：{e}")

        try:
            if os.path.exists("./data/processed/X_lstm.npy"):
                lstm_data = np.load("./data/processed/X_lstm.npy", allow_pickle=True)
                if len(lstm_data.shape) == 3:
                    input_dim = lstm_data.shape[2]
                    self.lstm_model = load_lstm_model(
                        input_dim=input_dim,
                        model_path="./models/lstm_model_best.pth",
                        hidden_dim=32,
                        n_heads=2,
                        n_layers=1
                    )
                    self.logger.info("LSTM模型加载完成")
                else:
                    self.logger.warning(f"LSTM数据维度错误，当前维度: {lstm_data.shape}")
            else:
                self.logger.warning("LSTM数据文件不存在")
        except Exception as e:
            self.logger.warning(f"LSTM模型加载失败：{e}")

    def evaluate_lgb(self, X_test, y_test):
        if self.lgb_model is None:
            self.logger.error("LightGBM模型未加载，跳过评估")
            return {}

        self.logger.info("开始评估LightGBM模型...")
        y_pred = self.lgb_model.predict(X_test)

        metrics = {
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "MAE": mean_absolute_error(y_test, y_pred),
            "R2": r2_score(y_test, y_pred),
            "MAPE": np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100,
            "Pearson": calculate_pearson_score(y_test, y_pred)
        }

        self.logger.info(f"LightGBM评估结果：{metrics}")
        return metrics

    def evaluate_lstm(self, X_test, y_test, batch_size=256):
        if self.lstm_model is None:
            self.logger.error("LSTM模型未加载，跳过评估")
            return {}

        self.logger.info("开始评估LSTM模型...")
        self.lstm_model.eval()

        y_pred = []
        with torch.no_grad():
            for i in range(0, len(X_test), batch_size):
                batch_x = torch.from_numpy(X_test[i:i + batch_size]).float().to(DEVICE)
                batch_pred, _ = self.lstm_model(batch_x)
                y_pred.extend(batch_pred.cpu().numpy())

        y_pred = np.array(y_pred)

        metrics = {
            "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
            "MAE": mean_absolute_error(y_test, y_pred),
            "R2": r2_score(y_test, y_pred),
            "MAPE": np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100,
            "Pearson": calculate_pearson_score(y_test, y_pred)
        }

        self.logger.info(f"LSTM评估结果：{metrics}")
        return metrics

    def plot_predictions(self, y_test_lgb, y_test_lstm):
        try:
            self.logger.info("绘制预测结果对比图...")

            y_pred_lgb = None
            y_test_sample = None
            if self.lgb_model and len(y_test_lgb) > 0:
                sample_size = min(500, len(y_test_lgb))
                X_sample = np.load("./data/processed/X_lgb.npy")[:sample_size]
                y_test_sample = y_test_lgb[:sample_size]
                y_pred_lgb = self.lgb_model.predict(X_sample)[:sample_size]

            y_pred_lstm = None
            y_test_lstm_sample = None
            if self.lstm_model and len(y_test_lstm) > 0:
                sample_size = min(500, len(y_test_lstm))
                X_sample = np.load("./data/processed/X_lstm.npy")[:sample_size]
                y_test_lstm_sample = y_test_lstm[:sample_size]

                with torch.no_grad():
                    batch_x = torch.from_numpy(X_sample).float().to(DEVICE)
                    batch_pred, _ = self.lstm_model(batch_x)
                    y_pred_lstm = batch_pred.cpu().numpy()[:sample_size]

            plt.figure(figsize=(16, 8))

            if y_pred_lgb is not None and y_test_sample is not None:
                plt.plot(y_test_sample, label="真实波动率", alpha=0.9, linewidth=2, color="#2E86AB")
                plt.plot(y_pred_lgb, label="LightGBM预测", alpha=0.8, linewidth=2, color="#A23B72")

            if y_pred_lstm is not None and y_test_lstm_sample is not None:
                if y_pred_lgb is None:
                    plt.plot(y_test_lstm_sample, label="真实波动率", alpha=0.9, linewidth=2, color="#2E86AB")
                plt.plot(y_pred_lstm, label="BiLSTM-Attention预测", alpha=0.8, linewidth=2, color="#F18F01")

            plt.xlabel("样本序号", fontsize=12)
            plt.ylabel("波动率", fontsize=12)
            plt.title("股票波动率预测结果对比", fontsize=14, fontweight="bold")
            plt.legend(fontsize=11)
            plt.grid(alpha=0.3)
            plt.tight_layout()

            os.makedirs("./plots", exist_ok=True)
            plt.savefig("./plots/predictions.png", dpi=300, bbox_inches="tight")
            plt.close()
            self.logger.info("预测对比图已保存至：./plots/predictions.png")
        except Exception as e:
            self.logger.warning(f"绘图失败：{e}")

    def evaluate_all(self, X_test_lgb, y_test_lgb, X_test_lstm, y_test_lstm):
        self.logger.info("========== 模型评估阶段 ==========")

        lgb_metrics = self.evaluate_lgb(X_test_lgb, y_test_lgb)

        lstm_metrics = self.evaluate_lstm(X_test_lstm, y_test_lstm) if len(X_test_lstm) > 0 else {}

        self.plot_predictions(y_test_lgb, y_test_lstm)

        return {
            "LightGBM": lgb_metrics,
            "LSTM-Attention": lstm_metrics
        }