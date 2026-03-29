import os
import gc
import joblib
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path
from sklearn.preprocessing import StandardScaler

def init_project():
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(filename)s:%(lineno)d - %(message)s",
        handlers=[
            logging.FileHandler("./logs/train.log", encoding="utf-8"),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    return logger

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except:
        pass
    os.environ["PYTHONHASHSEED"] = str(seed)

def calculate_wap1(df):
    wap1 = (df['bid_price1'] * df['ask_size1'] + df['ask_price1'] * df['bid_size1']) / (
            df['bid_size1'] + df['ask_size1'] + 1e-8)
    return wap1.fillna(0)

logger = init_project()
set_seed()
DEVICE = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"

class OptiverDataProcessor:
    def __init__(self, raw_data_path, window_size=600, seq_len=30):
        self.raw_data_path = Path(raw_data_path)
        self.window_size = window_size
        self.seq_len = seq_len
        self.lgb_feat_names = []
        self.scaler = StandardScaler()
        self.MAX_STOCK_NUM = 5
        self.processed_dir = Path("./data/processed")
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.MAX_ROWS_PER_STOCK = 10000
        logger.info(
            f"数据处理器初始化：处理{self.MAX_STOCK_NUM}支股票，每支{self.MAX_ROWS_PER_STOCK}行，LSTM序列长度{seq_len}")

    def load_raw_data(self):
        logger.info(f"开始加载Parquet格式数据：{self.MAX_STOCK_NUM}支股票+每支{self.MAX_ROWS_PER_STOCK}行...")

        book_path = self.raw_data_path / "book_train.parquet"
        if not book_path.exists():
            raise FileNotFoundError(f"订单簿数据路径不存在：{book_path}")

        book_dfs = []
        loaded_stock_count = 0
        core_book_cols = ["time_id", "seconds_in_bucket", "bid_price1", "ask_price1", "bid_size1", "ask_size1"]

        target_stock_ids = [0, 1, 10, 100, 101]
        stock_folders = [f for f in sorted(list(book_path.glob("stock_id=*")))
                         if int(f.name.split("=")[1]) in target_stock_ids]

        logger.info(f"待加载订单簿股票数：{len(stock_folders)}（目标{self.MAX_STOCK_NUM}支）")

        for idx, stock_folder in enumerate(stock_folders):
            stock_id = int(stock_folder.name.split("=")[1])
            logger.info(f"加载订单簿：第{idx + 1}/{len(stock_folders)}支 | stock_id={stock_id}")

            stock_book_dfs = []
            for file in stock_folder.glob("*.parquet"):
                df = pd.read_parquet(file, columns=core_book_cols)
                df["stock_id"] = stock_id
                stock_book_dfs.append(df)

            if stock_book_dfs:
                stock_df = pd.concat(stock_book_dfs, ignore_index=True)
                if len(stock_df) > self.MAX_ROWS_PER_STOCK:
                    stock_df = stock_df.sample(n=self.MAX_ROWS_PER_STOCK, random_state=42)
                book_dfs.append(stock_df)
                logger.info(f"股票{stock_id}订单簿数据：{len(stock_df)}行")
            else:
                logger.warning(f"股票{stock_id}无订单簿数据")

            loaded_stock_count += 1
            if loaded_stock_count >= self.MAX_STOCK_NUM:
                break

        ob_df = pd.concat(book_dfs, ignore_index=True)
        del book_dfs
        gc.collect()

        trade_path = self.raw_data_path / "trade_train.parquet"
        if not trade_path.exists():
            raise FileNotFoundError(f"交易数据路径不存在：{trade_path}")

        trade_dfs = []
        loaded_stock_count = 0
        core_trade_cols = ["time_id", "seconds_in_bucket", "price", "size"]

        stock_folders = [f for f in sorted(list(trade_path.glob("stock_id=*")))
                         if int(f.name.split("=")[1]) in target_stock_ids]
        logger.info(f"待加载交易股票数：{len(stock_folders)}（目标{self.MAX_STOCK_NUM}支）")

        for idx, stock_folder in enumerate(stock_folders):
            stock_id = int(stock_folder.name.split("=")[1])
            logger.info(f"加载交易数据：第{idx + 1}/{len(stock_folders)}支 | stock_id={stock_id}")

            stock_trade_dfs = []
            for file in stock_folder.glob("*.parquet"):
                df = pd.read_parquet(file, columns=core_trade_cols)
                df["stock_id"] = stock_id
                stock_trade_dfs.append(df)

            if stock_trade_dfs:
                stock_df = pd.concat(stock_trade_dfs, ignore_index=True)
                if len(stock_df) > self.MAX_ROWS_PER_STOCK:
                    stock_df = stock_df.sample(n=self.MAX_ROWS_PER_STOCK, random_state=42)
                trade_dfs.append(stock_df)
                logger.info(f"股票{stock_id}交易数据：{len(stock_df)}行")
            else:
                logger.warning(f"股票{stock_id}无交易数据")

            loaded_stock_count += 1
            if loaded_stock_count >= self.MAX_STOCK_NUM:
                break

        trade_df = pd.concat(trade_dfs, ignore_index=True)
        del trade_dfs
        gc.collect()

        ob_df = ob_df.astype({
            "stock_id": np.int16,
            "time_id": np.int32,
            "seconds_in_bucket": np.int16,
            "bid_price1": np.float32,
            "ask_price1": np.float32,
            "bid_size1": np.float32,
            "ask_size1": np.float32
        })

        trade_df = trade_df.astype({
            "stock_id": np.int16,
            "time_id": np.int32,
            "seconds_in_bucket": np.int16,
            "price": np.float32,
            "size": np.float32
        })

        train_labels = pd.read_csv(
            self.raw_data_path / "train.csv",
            usecols=["stock_id", "time_id", "target"],
            dtype={"stock_id": np.int16, "time_id": np.int32, "target": np.float32}
        )
        train_labels = train_labels[train_labels["stock_id"].isin(target_stock_ids)]

        df = pd.merge(ob_df, trade_df, on=["stock_id", "time_id", "seconds_in_bucket"], how="left")
        del ob_df, trade_df
        gc.collect()

        df = pd.merge(df, train_labels, on=["stock_id", "time_id"], how="left")
        del train_labels
        gc.collect()

        df = df.sort_values(by=["stock_id", "time_id", "seconds_in_bucket"]).reset_index(drop=True)
        df = df.dropna(subset=["target"])
        df["target"] = df["target"].astype(np.float32)

        final_dfs = []
        for stock_id in df["stock_id"].unique():
            stock_df = df[df["stock_id"] == stock_id]
            if len(stock_df) > self.MAX_ROWS_PER_STOCK:
                stock_df = stock_df.sample(n=self.MAX_ROWS_PER_STOCK, random_state=42)
            final_dfs.append(stock_df)

        df = pd.concat(final_dfs, ignore_index=True)

        mem_usage = df.memory_usage(deep=True).sum() / 1024 / 1024
        logger.info(
            f"数据加载完成：总数据量{df.shape}, 包含{df['stock_id'].nunique()}支股票，每支最多{self.MAX_ROWS_PER_STOCK}行，内存占用{mem_usage:.2f}MB")

        return df

    def clean_data(self, df):
        logger.info("开始数据清洗...")
        numeric_cols = ["bid_price1", "ask_price1", "bid_size1", "ask_size1", "price", "size"]

        df[numeric_cols] = df.groupby("stock_id")[numeric_cols].transform(
            lambda x: x.ffill().bfill()
        )

        for col in ["bid_price1", "ask_price1"]:
            for stock_id in df["stock_id"].unique():
                mask = df["stock_id"] == stock_id
                mean = df.loc[mask, col].mean()
                std = df.loc[mask, col].std()
                df = df[~(mask & ((df[col] < mean - 3 * std) | (df[col] > mean + 3 * std)))]

        df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["target"])
        logger.info(f"清洗完成，剩余数据量：{df.shape}")
        return df

    def calculate_rsi(self, series, window=14):
        delta = series.diff()
        gain = delta.mask(delta < 0, 0)
        loss = -delta.mask(delta > 0, 0)

        avg_gain = gain.rolling(window=window, min_periods=1).mean()
        avg_loss = loss.rolling(window=window, min_periods=1).mean()

        rs = avg_gain / (avg_loss + 1e-8)
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)

    def calculate_macd(self, series, fast=12, slow=26, signal=9):
        ema_fast = series.ewm(span=fast, adjust=False).mean()
        ema_slow = series.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal, adjust=False).mean()
        return macd, signal_line

    def create_target(self, df):
        logger.info("构建核心特征（WAP+收益率+波动率+技术指标）...")
        df = df.reset_index(drop=True)

        df["wap1"] = calculate_wap1(df).astype(np.float32)

        df["log_return1"] = df.groupby("stock_id")["wap1"].transform(
            lambda x: np.log(x / x.shift(1))
        ).fillna(0).astype(np.float32)

        for window in [20, 50]:
            df[f"price_volatility_{window}"] = df.groupby("stock_id")["wap1"].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            ).fillna(0).astype(np.float32)

        df["volume"] = df["size"].fillna(0).astype(np.float32)
        df["volume_ma20"] = df.groupby("stock_id")["volume"].transform(
            lambda x: x.rolling(window=20, min_periods=1).mean()
        ).fillna(0).astype(np.float32)

        df["rsi14"] = 50.0
        df["macd"] = 0.0
        df["macd_signal"] = 0.0
        df["bb_mid"] = 0.0
        df["bb_std"] = 0.0
        df["bb_upper"] = 0.0
        df["bb_lower"] = 0.0

        stock_ids = df["stock_id"].unique()

        for stock_id in stock_ids:
            mask = df["stock_id"] == stock_id
            stock_df = df[mask].copy()

            stock_df["rsi14"] = self.calculate_rsi(stock_df["log_return1"])

            macd, signal = self.calculate_macd(stock_df["wap1"])
            stock_df["macd"] = macd
            stock_df["macd_signal"] = signal

            stock_df["bb_mid"] = stock_df["wap1"].rolling(20, min_periods=1).mean()
            stock_df["bb_std"] = stock_df["wap1"].rolling(20, min_periods=1).std()
            stock_df["bb_upper"] = stock_df["bb_mid"] + 2 * stock_df["bb_std"]
            stock_df["bb_lower"] = stock_df["bb_mid"] - 2 * stock_df["bb_std"]

            df.loc[mask, "rsi14"] = stock_df["rsi14"].values
            df.loc[mask, "macd"] = stock_df["macd"].values
            df.loc[mask, "macd_signal"] = stock_df["macd_signal"].values
            df.loc[mask, "bb_mid"] = stock_df["bb_mid"].values
            df.loc[mask, "bb_std"] = stock_df["bb_std"].values
            df.loc[mask, "bb_upper"] = stock_df["bb_upper"].values
            df.loc[mask, "bb_lower"] = stock_df["bb_lower"].values

        df["rsi14"] = df["rsi14"].astype(np.float32)
        df["macd"] = df["macd"].astype(np.float32)
        df["macd_signal"] = df["macd_signal"].astype(np.float32)
        df["bb_mid"] = df["bb_mid"].astype(np.float32)
        df["bb_std"] = df["bb_std"].astype(np.float32)
        df["bb_upper"] = df["bb_upper"].astype(np.float32)
        df["bb_lower"] = df["bb_lower"].astype(np.float32)

        logger.info("核心特征+技术指标构建完成")
        return df

    def build_lgb_features(self, df):
        logger.info("构建LightGBM特征（增强版）...")
        df = df.reset_index(drop=True)

        df["spread1"] = (df["ask_price1"] - df["bid_price1"]).astype(np.float32)
        df["imbalance1"] = ((df["bid_size1"] - df["ask_size1"]) / (df["bid_size1"] + df["ask_size1"] + 1e-8)).fillna(
            0).astype(np.float32)
        df["spread_ratio"] = (df["spread1"] / df["wap1"]).fillna(0).astype(np.float32)

        df["total_size1"] = (df["bid_size1"] + df["ask_size1"]).astype(np.float32)
        df["price_imbalance"] = (
                (df["bid_price1"] - df["ask_price1"]) / (df["bid_price1"] + df["ask_price1"] + 1e-8)).fillna(
            0).astype(np.float32)

        base_feats = ["log_return1", "spread1", "spread_ratio", "rsi14", "macd"]
        windows = [20, 50]
        feature_cols = []

        for feat in base_feats:
            logger.info(f"计算特征 {feat} 的多窗口统计量...")
            for win in windows:
                col_mean = f"{feat}_mean_{win}"
                df[col_mean] = df.groupby("stock_id")[feat].transform(
                    lambda x: x.rolling(window=win, min_periods=1).mean()
                ).fillna(0).astype(np.float32)

                col_std = f"{feat}_std_{win}"
                df[col_std] = df.groupby("stock_id")[feat].transform(
                    lambda x: x.rolling(window=win, min_periods=1).std()
                ).fillna(0).astype(np.float32)

                col_skew = f"{feat}_skew_{win}"
                df[col_skew] = df.groupby("stock_id")[feat].transform(
                    lambda x: x.rolling(window=win, min_periods=5).skew()
                ).fillna(0).astype(np.float32)

                col_kurt = f"{feat}_kurt_{win}"
                df[col_kurt] = df.groupby("stock_id")[feat].transform(
                    lambda x: x.rolling(window=win, min_periods=5).kurt()
                ).fillna(0).astype(np.float32)

                feature_cols += [col_mean, col_std, col_skew, col_kurt]

        feature_cols += [
            "price_volatility_20", "price_volatility_50", "volume_ma20",
            "rsi14", "macd", "macd_signal", "bb_mid", "bb_std",
            "imbalance1", "spread_ratio", "total_size1", "price_imbalance"
        ]

        feature_cols = list(set(feature_cols))
        feature_cols = [col for col in feature_cols if col in df.columns]

        df = df.dropna(subset=feature_cols + ["target"])
        self.lgb_feat_names = feature_cols

        with open(self.processed_dir / "lgb_feat_names.txt", "w") as f:
            f.write("\n".join(feature_cols))

        X = df[feature_cols].values.astype(np.float32)
        y = df["target"].values.astype(np.float32)

        logger.info(f"LightGBM特征完成：维度{X.shape}（样本数×特征数），特征数{len(feature_cols)}")
        return X, y, df

    def build_lstm_features(self, df):
        logger.info(f"构建LSTM特征（序列长度{self.seq_len}）...")
        df = df.reset_index(drop=True)

        ts_feats = [
            "wap1", "spread1", "imbalance1", "volume", "log_return1",
            "spread_ratio", "price_volatility_20", "volume_ma20",
            "rsi14", "macd", "bb_mid"
        ]
        ts_feats = [col for col in ts_feats if col in df.columns]

        X_list = []
        y_list = []

        stock_ids = sorted(df["stock_id"].unique())[:self.MAX_STOCK_NUM]
        logger.info(f"待处理LSTM股票数：{len(stock_ids)}（目标{self.MAX_STOCK_NUM}支）")

        for idx, stock_id in enumerate(stock_ids):
            logger.info(f"\n处理LSTM时序：第{idx + 1}/{len(stock_ids)}支 | stock_id={stock_id}")

            stock_df = df[df["stock_id"] == stock_id][ts_feats + ["target"]].reset_index(drop=True)
            if len(stock_df) > self.MAX_ROWS_PER_STOCK:
                stock_df = stock_df.sample(n=self.MAX_ROWS_PER_STOCK, random_state=42)
            stock_len = len(stock_df)

            if stock_len < self.seq_len:
                logger.warning(f"股票{stock_id}数据量{stock_len} < 序列长度{self.seq_len}，跳过")
                del stock_df
                gc.collect()
                continue

            stock_df[ts_feats] = self.scaler.fit_transform(stock_df[ts_feats])

            n_samples = min(stock_len - self.seq_len, 8000)

            if n_samples <= 0:
                del stock_df
                gc.collect()
                continue

            features = stock_df[ts_feats].values.astype(np.float32)
            targets = stock_df["target"].values.astype(np.float32)

            X_seq = []
            y_seq = []
            for i in range(n_samples):
                X_seq.append(features[i:i + self.seq_len])
                y_seq.append(targets[i + self.seq_len])

            X_seq = np.array(X_seq)
            y_seq = np.array(y_seq)

            X_list.append(X_seq)
            y_list.append(y_seq)

            logger.info(f"股票{stock_id}：生成{len(X_seq)}个时序样本 | 形状{X_seq.shape}")

            del stock_df, features, targets, X_seq, y_seq
            gc.collect()

        if not X_list or not y_list:
            logger.warning("无有效LSTM时序数据")
            return np.array([]), np.array([])

        X = np.concatenate(X_list).astype(np.float32)
        y = np.concatenate(y_list).astype(np.float32)

        joblib.dump(self.scaler, self.processed_dir / "lstm_scaler.pkl")
        logger.info(f"LSTM特征完成：张量维度{X.shape} | 特征数{len(ts_feats)} | 内存占用{X.nbytes / 1024 / 1024:.2f}MB")

        return X, y

    def process_all(self):
        logger.info("========== 开始数据全流程处理 ==========")
        df_raw = self.load_raw_data()
        df_clean = self.clean_data(df_raw)
        del df_raw
        gc.collect()

        df_with_feat = self.create_target(df_clean)
        del df_clean
        gc.collect()

        X_lgb, y_lgb, df_lgb = self.build_lgb_features(df_with_feat)
        X_lstm, y_lstm = self.build_lstm_features(df_with_feat)
        del df_with_feat
        gc.collect()

        np.save(self.processed_dir / "X_lgb.npy", X_lgb)
        np.save(self.processed_dir / "y_lgb.npy", y_lgb)
        if len(X_lstm) > 0:
            np.save(self.processed_dir / "X_lstm.npy", X_lstm)
            np.save(self.processed_dir / "y_lstm.npy", y_lstm)

        logger.info("数据处理完成！所有文件已保存至./data/processed/")
        return {
            'lgb': (X_lgb, y_lgb),
            'lstm': (X_lstm, y_lstm),
            'df': df_lgb
        }

if __name__ == "__main__":
    processor = OptiverDataProcessor(raw_data_path="E:\\pythonProject1\\optiver_volatility_pred\\data\\raw")
    processor.process_all()