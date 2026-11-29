"""Frozen pre-refactor filter block from 5e44d00f. Test oracle only."""
import pandas as pd

def original_filters(self, symbol, df_5min, macd_scores):
    # ロング: 既存の CCI / RSI フィルターを維持
    if {'RSI', 'CCI'}.issubset(df_5min.columns):
        rsi = df_5min['RSI'].fillna(50)
        cci = df_5min['CCI'].fillna(0)

        sell_filter = (cci >= 0) & (rsi >= 60)
        df_5min.loc[~sell_filter, 'sell_signal'] = False

    if symbol in ['eth_jpy', 'bcc_jpy', 'xrp_jpy', 'ltc_jpy']:

        # 1. ADX過熱時のLong禁止
        if 'ADX' in df_5min.columns:
            adx = df_5min['ADX'].fillna(0)
            df_5min.loc[adx >= 50, 'sell_signal'] = False

        # 2. 過熱スコアが複数重なったLongを禁止
        overheat_count = pd.Series(0, index=df_5min.index)

        if 'bb_score_short' in df_5min.columns:
            overheat_count += (df_5min['bb_score_short'].fillna(0) > 0.66).astype(int)

        if 'rsi_score_short' in df_5min.columns:
            overheat_count += (df_5min['rsi_score_short'].fillna(0) > 0.66).astype(int)

        if 'cci_score_short' in df_5min.columns:
            overheat_count += (df_5min['cci_score_short'].fillna(0) > 0.66).astype(int)

        # 3指標のうち2つ以上が過熱している場合だけLong禁止
        df_5min.loc[overheat_count >= 2, 'sell_signal'] = False

    # ショート: ATR + ADX フィルターに変更
    if {'ADX', 'atr_score_short'}.issubset(df_5min.columns):
        adx = df_5min['ADX'].fillna(0)
        atr_score_buy = df_5min['atr_score_short'].fillna(0)

        buy_filter = (atr_score_buy >= 0.7) & (adx >= 20)
        df_5min.loc[~buy_filter, 'buy_signal'] = False

    # =========================
    # Short改善フィルター v1
    # 前提:
    #   buy_signal  = Short
    #   sell_signal = Long
    # 目的:
    #   MACDがショート方向を支持していないShortを除外する
    # =========================
    if 'macd_score_short' in df_5min.columns:
        macd_short = df_5min['macd_score_short'].fillna(0)

        # まずは安全運用なら 0.4
        # 分析結果を強く反映するなら 0.5
        df_5min.loc[macd_short < 0.5, 'buy_signal'] = False

    if self.exchange_settings_gmo.get("live_trade", False) or getattr(self, "is_backtest", False):
        if symbol == 'bcc_jpy':
            df_5min.loc[df_5min['adx_score_long'] < 0.00435, 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.408, 0.454), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_short'].between(0.079, 0.136), 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_short'].between(0.226, 0.254), 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_short'].between(0.278, 0.337), 'sell_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.4, 0.48), 'buy_signal'] = False
            df_5min.loc[df_5min['mfi_score_long'].between(0.1, 0.154), 'buy_signal'] = False
            df_5min.loc[df_5min['mfi_score_long'].between(0.456, 0.536), 'buy_signal'] = False
            df_5min.loc[df_5min['mfi_score_long'].between(0.565, 0.64), 'buy_signal'] = False
            df_5min.loc[df_5min['mfi_score_long'] > 0.79, 'buy_signal'] = False
            df_5min.loc[df_5min['mfi_score_short'].between(0.391, 0.431), 'sell_signal'] = False
            df_5min.loc[df_5min['mfi_score_short'].between(0.657, 0.751), 'sell_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.475, 0.57), 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_short'].between(0.205, 0.237), 'sell_signal'] = False
            df_5min.loc[df_5min['rsi_score_short'].between(0.33, 0.42), 'sell_signal'] = False
            df_5min.loc[df_5min['rsi_score_short'].between(0.556, 0.645), 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.14, 0.175), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_short'] < 0.0594, 'sell_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.0367, 0.0546), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.155, 0.173), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.186, 0.222), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_short'].between(0.129, 0.152), 'sell_signal'] = False
            df_5min.loc[df_5min['bb_score_long'] > 0.75, 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_short'] > 0.74, 'sell_signal'] = False
            df_5min.loc[df_5min['atr_score_long'].between(0.675, 0.95), 'buy_signal'] = False

        if symbol == 'doge_jpy':
            df_5min.loc[df_5min['atr_score_short'].between(0.0385, 0.15), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.625, 0.662), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_short'] < 0.03741, 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.1, 0.18), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.228, 0.297), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.33, 0.382), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.437, 0.582), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.822, 0.826), 'sell_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.151, 0.165), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_short'].between(0.191, 0.225), 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.553, 0.606), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.715, 0.845), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_short'] > 0.867, 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_short'].between(0.315, 0.377), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_long'] > 0.997, 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.143, 0.21), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.35, 0.375), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.413, 0.444), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.468, 0.51), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.565, 0.605), 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.13, 0.222), 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.613, 0.68), 'buy_signal'] = False

        if symbol == 'sol_jpy':
            df_5min.loc[df_5min['atr_score_long'].between(0.0067, 0.0366), 'buy_signal'] = False
            df_5min.loc[df_5min['atr_score_short'].between(0.045, 0.11), 'sell_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.573, 0.61), 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'] > 0.757, 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_short'].between(0.12, 0.18), 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.114, 0.149), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.17, 0.264), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.444, 0.56), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.2, 0.25), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_short'] < 0.15, 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'] > 0.919, 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_short'].between(0.3, 0.355), 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_short'].between(0.428, 0.496), 'sell_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.2, 0.235), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.425, 0.49), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_short'].between(0.457, 0.552), 'sell_signal'] = False
            df_5min.loc[df_5min['bb_score_short'] > 0.571, 'sell_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.2, 0.223), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_short'].between(0.0566, 0.0848), 'sell_signal'] = False

        if symbol == 'ada_jpy':
            df_5min.loc[df_5min['atr_score_long'].between(0.475, 0.59), 'buy_signal'] = False
            df_5min.loc[df_5min['atr_score_short'].between(0.235, 0.296), 'sell_signal'] = False
            df_5min.loc[df_5min['atr_score_short'].between(0.38, 0.527), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.35, 0.63), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.8, 0.95), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_short'] < 0.0011, 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.108, 0.188), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.51, 0.645), 'sell_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.105, 0.138), 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.233, 0.286), 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.555, 0.617), 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.691, 0.743), 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'] > 0.768, 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_short'].between(0.247, 0.372), 'sell_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.315, 0.37), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_short'] > 0.534, 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_long'] > 0.786, 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.25, 0.296), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.33, 0.36), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.493, 0.547), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.57, 0.616), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_short'].between(0.446, 0.482), 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_short'].between(0.6, 0.685), 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_short'] > 0.786, 'sell_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.13, 0.145), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.173, 0.2), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.215, 0.33), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_short'].between(0.2, 0.25), 'sell_signal'] = False

        if symbol == 'ltc_jpy':
            df_5min.loc[df_5min['atr_score_long'].between(0.61, 0.727), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.2, 0.3), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.494, 0.535), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.58, 0.663), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.722, 0.765), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_short'].between(0.215, 0.255), 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_short'] < 0.12, 'sell_signal'] = False
            df_5min.loc[df_5min['atr_score_short'].between(0.11, 0.225), 'sell_signal'] = False
            df_5min.loc[df_5min['atr_score_short'].between(0.239, 0.408), 'sell_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.143, 0.305), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.4, 0.409), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.503, 0.554), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'] > 0.686, 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_short'].between(0.566, 0.72), 'sell_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.165, 0.184), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_short'].between(0.0369, 0.0806), 'sell_signal'] = False
            df_5min.loc[df_5min['ma_score_short'].between(0.13, 0.162), 'sell_signal'] = False
            df_5min.loc[df_5min['ma_score_short'] > 0.25, 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.321, 0.395), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.468, 0.562), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.11, 0.145), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.217, 0.305), 'sell_signal'] = False

        if symbol == 'eth_jpy':
            df_5min.loc[df_5min['bb_score_short'].between(0.422, 0.445), 'sell_signal'] = False
            df_5min.loc[df_5min['bb_score_short'] > 0.551, 'sell_signal'] = False
            df_5min.loc[df_5min['mfi_score_long'].between(0.27, 0.29), 'buy_signal'] = False
            df_5min.loc[df_5min['mfi_score_short'].between(0.285, 0.31), 'sell_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.0758, 0.09), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_short'].between(0.15, 0.17), 'sell_signal'] = False
            df_5min.loc[df_5min['atr_score_long'].between(0.712, 0.952), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.4, 0.5), 'buy_signal'] = False
            df_5min.loc[df_5min['mfi_score_short'] > 0.54, 'sell_signal'] = False

        if symbol == 'xrp_jpy':
            df_5min.loc[df_5min['atr_score_long'].between(0.15, 0.228), 'buy_signal'] = False
            df_5min.loc[df_5min['atr_score_short'].between(0.013, 0.124), 'sell_signal'] = False
            df_5min.loc[df_5min['atr_score_short'].between(0.93, 0.989), 'sell_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.31, 0.42), 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'].between(0.575, 0.612), 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_long'] > 0.643, 'buy_signal'] = False
            df_5min.loc[df_5min['rsi_score_short'].between(0.228, 0.5), 'sell_signal'] = False
            df_5min.loc[df_5min['rsi_score_short'].between(0.572, 0.593), 'sell_signal'] = False
            df_5min.loc[df_5min['rsi_score_short'].between(0.702, 0.724), 'sell_signal'] = False
            df_5min.loc[df_5min['mfi_score_long'].between(0.48, 0.54), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_long'].between(0.0178, 0.121), 'buy_signal'] = False
            df_5min.loc[df_5min['cci_score_short'] < 0.084, 'sell_signal'] = False
            df_5min.loc[df_5min['cci_score_short'].between(0.61, 0.69), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.0348, 0.1), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.382, 0.481), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_long'].between(0.66, 0.78), 'buy_signal'] = False
            df_5min.loc[df_5min['adx_score_short'] < 0.155, 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.221, 0.306), 'sell_signal'] = False
            df_5min.loc[df_5min['adx_score_short'].between(0.7, 0.763), 'sell_signal'] = False
            df_5min.loc[df_5min['ma_score_long'].between(0.175, 0.22), 'buy_signal'] = False
            df_5min.loc[df_5min['ma_score_long'] > 0.293, 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.251, 0.278), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.478, 0.573), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_long'].between(0.67, 0.896), 'buy_signal'] = False
            df_5min.loc[df_5min['bb_score_short'] > 0.78, 'sell_signal'] = False

    else:
        self._apply_rule_thresholds(
            df_5min,
            symbol,
            timeframe="15m",
            version=getattr(self, "rules_version", None)  # 未定義なら None でOK
        )

    # =========================
    # Long改善フィルター: MACDロングスコアが0.5以上0.8未満のLongを除外
    # sell_signal が Long に対応するため、buy_signal は変更しない
    # =========================
    if 'macd_score_long' in df_5min.columns:
        macd_long = df_5min['macd_score_long']
        blocked_long = (macd_long >= 0.5) & (macd_long < 0.8)
        df_5min.loc[blocked_long, 'sell_signal'] = False

    # =========================
    # Long改善フィルター v1
    # 前提:
    #   buy_signal  = Short
    #   sell_signal = Long
    # 目的:
    #   MACDが強すぎ、かつADXスコアも反応している
    #   上昇後半の飛び乗りLongを除外する
    # =========================
    if {'macd_score_long', 'adx_score_long'}.issubset(df_5min.columns):
        macd_long = df_5min['macd_score_long'].fillna(0)
        adx_score_long = df_5min['adx_score_long'].fillna(0)

        overheated_long = (
            (macd_long >= 0.8) &
            (adx_score_long >= 0.1)
        )

        df_5min.loc[overheated_long, 'sell_signal'] = False

    if 'EMA_long' in df_5min.columns and len(df_5min) > 1:
        prev_price = df_5min['close'].shift(1)
        prev_ma = df_5min['EMA_long'].shift(1)

        window = 2  # 過去3本で判定（調整可）

        # 過去window本すべてで価格 <= EMAなら買いシグナル無効化
        buy_mask = (prev_price <= prev_ma).rolling(window).apply(lambda x: x.all(), raw=True).astype(bool)
        df_5min.loc[buy_mask, 'buy_signal'] = False

        # 過去window本すべてで価格 >= EMAなら売りシグナル無効化
        sell_mask = (prev_price >= prev_ma).rolling(window).apply(lambda x: x.all(), raw=True).astype(bool)
        df_5min.loc[sell_mask, 'sell_signal'] = False

    # 欠損・基準幅ゼロ・ウォームアップ不足は方向を推定せず新規エントリー不可。
    df_5min.loc[~macd_scores['macd_score_ready'], ['buy_signal', 'sell_signal']] = False
    return df_5min
