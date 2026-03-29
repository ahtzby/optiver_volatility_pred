__version__ = "1.0.0"
__author__ = "Optiver Volatility Prediction"
# 全局变量
SEQ_LEN = 60  # LSTM序列长度
WINDOW_SIZE = 600  # 波动率计算窗口(秒)
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"