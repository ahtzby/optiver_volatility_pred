import os
import numpy as np
import torch
import torch.nn as nn
import lightgbm as lgb
import joblib
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import scipy.stats as stats

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def calculate_pearson_score(y_true, y_pred):
    if len(y_true) < 2 or np.std(y_true) < 1e-8 or np.std(y_pred) < 1e-8:
        return 0.0
    return stats.pearsonr(y_true, y_pred)[0]

class BiLSTMAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim=32, n_heads=2, n_layers=1, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim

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

class OptiverTrainer:
    def __init__(self, model_dir="./models", processed_dir="./data/processed"):
        self.model_dir = model_dir
        self.processed_dir = processed_dir
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(processed_dir, exist_ok=True)
        self.logger = None
        self.scaler = None

    def set_logger(self, logger):
        self.logger = logger

    def _log(self, msg):
        if self.logger:
            self.logger.info(msg)
        else:
            print(msg)

    def save_scaler(self, scaler):
        self.scaler = scaler
        scaler_path = os.path.join(self.processed_dir, "lstm_scaler.pkl")
        joblib.dump(scaler, scaler_path, protocol=4)
        self._log(f"标准化器已保存至: {scaler_path}")

    def save_feature_names(self, feat_names):
        feat_path = os.path.join(self.processed_dir, "lgb_feat_names.txt")
        with open(feat_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(feat_names))
        self._log(f"特征名已保存至: {feat_path}")

    def train_lgb(self, X_lgb, y_lgb, feat_names=None, df_lgb=None):
        self._log("开始训练LightGBM模型")

        X_train, X_val, y_train, y_val = train_test_split(
            X_lgb, y_lgb, test_size=0.2, random_state=42
        )

        lgb_params = {
            'objective': 'regression',
            'metric': 'mse',
            'boosting_type': 'gbdt',
            'learning_rate': 0.05,
            'num_leaves': 31,
            'max_depth': 5,
            'n_estimators': 200,
            'random_state': 42,
            'verbosity': -1
        }

        lgb_model = lgb.LGBMRegressor(**lgb_params)

        early_stopping = lgb.callback.early_stopping(
            stopping_rounds=20,
            first_metric_only=True,
            verbose=True
        )

        log_evaluation = lgb.callback.log_evaluation(
            period=50,
            show_stdv=True
        )

        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[early_stopping, log_evaluation]
        )

        best_iteration = lgb_model.best_iteration_ if hasattr(lgb_model, 'best_iteration_') else None

        y_train_pred = lgb_model.predict(X_train, num_iteration=best_iteration)
        y_val_pred = lgb_model.predict(X_val, num_iteration=best_iteration)

        metrics = {
            'train_mse': mean_squared_error(y_train, y_train_pred),
            'train_mae': mean_absolute_error(y_train, y_train_pred),
            'train_r2': r2_score(y_train, y_train_pred),
            'train_pearson': calculate_pearson_score(y_train, y_train_pred),
            'val_mse': mean_squared_error(y_val, y_val_pred),
            'val_mae': mean_absolute_error(y_val, y_val_pred),
            'val_r2': r2_score(y_val, y_val_pred),
            'val_pearson': calculate_pearson_score(y_val, y_val_pred)
        }

        try:
            lgb_model.booster_.save_model(os.path.join(self.model_dir, "lgb_model.txt"))
            self._log("LightGBM模型已保存为txt格式")
        except Exception as e:
            self._log(f"保存txt格式失败: {e}，尝试保存为pkl格式")
            joblib.dump(lgb_model, os.path.join(self.model_dir, "lgb_model.pkl"), protocol=4)

        if feat_names is not None:
            self.save_feature_names(feat_names)

        self._log(f"LightGBM训练完成 - 训练集MAE: {metrics['train_mae']:.6f}, R2: {metrics['train_r2']:.4f}")
        self._log(
            f"LightGBM验证集MAE: {metrics['val_mae']:.6f}, R2: {metrics['val_r2']:.4f}, Pearson: {metrics['val_pearson']:.6f}")

        return metrics

    def train_lstm(self, X_lstm, y_lstm):
        self._log("开始训练BiLSTM-Attention模型")

        train_size = int(0.8 * len(X_lstm))
        X_train, X_val = X_lstm[:train_size], X_lstm[train_size:]
        y_train, y_val = y_lstm[:train_size], y_lstm[train_size:]

        X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
        y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(DEVICE)
        X_val_tensor = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
        y_val_tensor = torch.tensor(y_val, dtype=torch.float32).to(DEVICE)

        input_dim = X_train.shape[-1]
        model = BiLSTMAttention(
            input_dim=input_dim,
            hidden_dim=32,
            n_heads=2,
            n_layers=1,
            dropout=0.1
        ).to(DEVICE)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

        batch_size = 64
        epochs = 10
        best_val_mae = float('inf')
        best_metrics = {}

        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            for i in range(0, len(X_train_tensor), batch_size):
                batch_x = X_train_tensor[i:i + batch_size]
                batch_y = y_train_tensor[i:i + batch_size]

                optimizer.zero_grad()
                outputs, _ = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * batch_x.shape[0]

            avg_train_loss = train_loss / len(X_train_tensor)

            model.eval()
            val_loss = 0.0
            y_val_pred = []

            with torch.no_grad():
                for i in range(0, len(X_val_tensor), batch_size):
                    batch_x = X_val_tensor[i:i + batch_size]
                    batch_y = y_val_tensor[i:i + batch_size]

                    outputs, _ = model(batch_x)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item() * batch_x.shape[0]

                    y_val_pred.extend(outputs.cpu().numpy())

            avg_val_loss = val_loss / len(X_val_tensor)
            y_val_pred = np.array(y_val_pred)

            val_mae = mean_absolute_error(y_val, y_val_pred)
            val_r2 = r2_score(y_val, y_val_pred)
            val_pearson = calculate_pearson_score(y_val, y_val_pred)

            scheduler.step(avg_val_loss)

            if val_mae < best_val_mae:
                best_val_mae = val_mae
                torch.save(
                    model.state_dict(),
                    os.path.join(self.model_dir, "lstm_model_best.pth"),
                    _use_new_zipfile_serialization=False
                )
                with torch.no_grad():
                    y_train_pred = model(X_train_tensor)[0].cpu().numpy()
                best_metrics = {
                    'train_mae': mean_absolute_error(y_train, y_train_pred),
                    'train_r2': r2_score(y_train, y_train_pred),
                    'val_mae': val_mae,
                    'val_r2': val_r2,
                    'val_pearson': val_pearson
                }

            self._log(
                f"Epoch [{epoch + 1}/{epochs}] - 训练损失: {avg_train_loss:.6f}, 验证损失: {avg_val_loss:.6f}")
            self._log(f"验证集MAE: {val_mae:.6f}, R2: {val_r2:.4f}, Pearson: {val_pearson:.6f}")

        self._log(
            f"LSTM训练完成 - 最优验证集MAE: {best_metrics['val_mae']:.6f}, R2: {best_metrics['val_r2']:.4f}")

        return best_metrics

if __name__ == "__main__":
    print("生成测试数据...")

    X_lgb_test = np.random.rand(1000, 20)
    y_lgb_test = np.random.rand(1000)
    feat_names_test = [f"feat_{i}" for i in range(20)]

    X_lstm_test = np.random.rand(1000, 20, 11)
    y_lstm_test = np.random.rand(1000)

    trainer = OptiverTrainer()

    print("\n=== 训练LightGBM ===")
    lgb_metrics = trainer.train_lgb(X_lgb_test, y_lgb_test, feat_names_test)

    print("\n=== 训练LSTM ===")
    lstm_metrics = trainer.train_lstm(X_lstm_test, y_lstm_test)

    print("\n训练完成！")
    print(f"LightGBM验证集R2: {lgb_metrics['val_r2']:.4f}")
    print(f"LSTM验证集R2: {lstm_metrics['val_r2']:.4f}")