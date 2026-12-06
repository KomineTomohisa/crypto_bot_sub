"""Legacy entry exclusions, extracted without changing predicates or order.

buy_signal means short; sell_signal means long. See docs/entry-filters.md.
"""
import numpy as np
import pandas as pd

def apply_common_exclusions(df_5min, disable, symbol):
    if {'RSI', 'CCI'}.issubset(df_5min.columns):
        rsi = df_5min['RSI'].fillna(50)
        cci = df_5min['CCI'].fillna(0)
        sell_filter = (cci >= 0) & (rsi >= 60)
        disable('common.long.rsi_cci_required', ~sell_filter, 'sell_signal')
    if symbol in ['eth_jpy', 'bcc_jpy', 'xrp_jpy', 'ltc_jpy']:
        if 'ADX' in df_5min.columns:
            adx = df_5min['ADX'].fillna(0)
            disable('common.long.adx_overheated', adx >= 50, 'sell_signal')
        overheat_count = pd.Series(0, index=df_5min.index)
        if 'bb_score_short' in df_5min.columns:
            overheat_count += (df_5min['bb_score_short'].fillna(0) > 0.66).astype(int)
        if 'rsi_score_short' in df_5min.columns:
            overheat_count += (df_5min['rsi_score_short'].fillna(0) > 0.66).astype(int)
        if 'cci_score_short' in df_5min.columns:
            overheat_count += (df_5min['cci_score_short'].fillna(0) > 0.66).astype(int)
        disable('common.long.multiple_overheated_scores', overheat_count >= 2, 'sell_signal')
    if {'ADX', 'atr_score_short'}.issubset(df_5min.columns):
        adx = df_5min['ADX'].fillna(0)
        atr_score_buy = df_5min['atr_score_short'].fillna(0)
        buy_filter = (atr_score_buy >= 0.7) & (adx >= 20)
        disable('common.short.atr_adx_required', ~buy_filter, 'buy_signal')
    if 'macd_score_short' in df_5min.columns:
        macd_short = df_5min['macd_score_short'].fillna(0)
        disable('common.short.macd_support_required', macd_short < 0.5, 'buy_signal')

def apply_bcc_jpy_exclusions(df_5min, disable, macd_scores=None):
    disable('bcc_jpy.short.adx_score_long_lt_0p00435', df_5min['adx_score_long'] < 0.00435, 'buy_signal')
    disable('bcc_jpy.short.rsi_score_long_between_0p408_0p454', df_5min['rsi_score_long'].between(0.408, 0.454), 'buy_signal')
    disable('bcc_jpy.long.cci_score_short_between_0p079_0p136', df_5min['cci_score_short'].between(0.079, 0.136), 'sell_signal')
    disable('bcc_jpy.long.cci_score_short_between_0p226_0p254', df_5min['cci_score_short'].between(0.226, 0.254), 'sell_signal')
    disable('bcc_jpy.long.cci_score_short_between_0p278_0p337', df_5min['cci_score_short'].between(0.278, 0.337), 'sell_signal')
    disable('bcc_jpy.short.bb_score_long_between_0p4_0p48', df_5min['bb_score_long'].between(0.4, 0.48), 'buy_signal')
    disable('bcc_jpy.short.mfi_score_long_between_0p1_0p154', df_5min['mfi_score_long'].between(0.1, 0.154), 'buy_signal')
    disable('bcc_jpy.short.mfi_score_long_between_0p456_0p536', df_5min['mfi_score_long'].between(0.456, 0.536), 'buy_signal')
    disable('bcc_jpy.short.mfi_score_long_between_0p565_0p64', df_5min['mfi_score_long'].between(0.565, 0.64), 'buy_signal')
    disable('bcc_jpy.short.mfi_score_long_gt_0p79', df_5min['mfi_score_long'] > 0.79, 'buy_signal')
    disable('bcc_jpy.long.mfi_score_short_between_0p391_0p431', df_5min['mfi_score_short'].between(0.391, 0.431), 'sell_signal')
    disable('bcc_jpy.long.mfi_score_short_between_0p657_0p751', df_5min['mfi_score_short'].between(0.657, 0.751), 'sell_signal')
    disable('bcc_jpy.short.rsi_score_long_between_0p475_0p57', df_5min['rsi_score_long'].between(0.475, 0.57), 'buy_signal')
    disable('bcc_jpy.long.rsi_score_short_between_0p205_0p237', df_5min['rsi_score_short'].between(0.205, 0.237), 'sell_signal')
    disable('bcc_jpy.long.rsi_score_short_between_0p33_0p42', df_5min['rsi_score_short'].between(0.33, 0.42), 'sell_signal')
    disable('bcc_jpy.long.rsi_score_short_between_0p556_0p645', df_5min['rsi_score_short'].between(0.556, 0.645), 'sell_signal')
    disable('bcc_jpy.short.cci_score_long_between_0p14_0p175', df_5min['cci_score_long'].between(0.14, 0.175), 'buy_signal')
    disable('bcc_jpy.long.adx_score_short_lt_0p0594', df_5min['adx_score_short'] < 0.0594, 'sell_signal')
    disable('bcc_jpy.short.ma_score_long_between_0p0367_0p0546', df_5min['ma_score_long'].between(0.0367, 0.0546), 'buy_signal')
    disable('bcc_jpy.short.ma_score_long_between_0p155_0p173', df_5min['ma_score_long'].between(0.155, 0.173), 'buy_signal')
    disable('bcc_jpy.short.ma_score_long_between_0p186_0p222', df_5min['ma_score_long'].between(0.186, 0.222), 'buy_signal')
    disable('bcc_jpy.long.ma_score_short_between_0p129_0p152', df_5min['ma_score_short'].between(0.129, 0.152), 'sell_signal')
    disable('bcc_jpy.short.bb_score_long_gt_0p75', df_5min['bb_score_long'] > 0.75, 'buy_signal')
    disable('bcc_jpy.long.bb_score_short_gt_0p74', df_5min['bb_score_short'] > 0.74, 'sell_signal')
    disable('bcc_jpy.short.atr_score_long_between_0p675_0p95', df_5min['atr_score_long'].between(0.675, 0.95), 'buy_signal')

def apply_doge_jpy_exclusions(df_5min, disable, macd_scores=None):
    disable('doge_jpy.long.atr_score_short_between_0p0385_0p15', df_5min['atr_score_short'].between(0.0385, 0.15), 'sell_signal')
    disable('doge_jpy.short.adx_score_long_between_0p625_0p662', df_5min['adx_score_long'].between(0.625, 0.662), 'buy_signal')
    disable('doge_jpy.long.adx_score_short_lt_0p03741', df_5min['adx_score_short'] < 0.03741, 'sell_signal')
    disable('doge_jpy.long.adx_score_short_between_0p1_0p18', df_5min['adx_score_short'].between(0.1, 0.18), 'sell_signal')
    disable('doge_jpy.long.adx_score_short_between_0p228_0p297', df_5min['adx_score_short'].between(0.228, 0.297), 'sell_signal')
    disable('doge_jpy.long.adx_score_short_between_0p33_0p382', df_5min['adx_score_short'].between(0.33, 0.382), 'sell_signal')
    disable('doge_jpy.long.adx_score_short_between_0p437_0p582', df_5min['adx_score_short'].between(0.437, 0.582), 'sell_signal')
    disable('doge_jpy.long.adx_score_short_between_0p822_0p826', df_5min['adx_score_short'].between(0.822, 0.826), 'sell_signal')
    disable('doge_jpy.short.ma_score_long_between_0p151_0p165', df_5min['ma_score_long'].between(0.151, 0.165), 'buy_signal')
    disable('doge_jpy.long.ma_score_short_between_0p191_0p225', df_5min['ma_score_short'].between(0.191, 0.225), 'sell_signal')
    disable('doge_jpy.short.cci_score_long_between_0p553_0p606', df_5min['cci_score_long'].between(0.553, 0.606), 'buy_signal')
    disable('doge_jpy.short.cci_score_long_between_0p715_0p845', df_5min['cci_score_long'].between(0.715, 0.845), 'buy_signal')
    disable('doge_jpy.long.cci_score_short_gt_0p867', df_5min['cci_score_short'] > 0.867, 'sell_signal')
    disable('doge_jpy.long.cci_score_short_between_0p315_0p377', df_5min['cci_score_short'].between(0.315, 0.377), 'sell_signal')
    disable('doge_jpy.short.adx_score_long_gt_0p997', df_5min['adx_score_long'] > 0.997, 'buy_signal')
    disable('doge_jpy.short.bb_score_long_between_0p143_0p21', df_5min['bb_score_long'].between(0.143, 0.21), 'buy_signal')
    disable('doge_jpy.short.bb_score_long_between_0p35_0p375', df_5min['bb_score_long'].between(0.35, 0.375), 'buy_signal')
    disable('doge_jpy.short.bb_score_long_between_0p413_0p444', df_5min['bb_score_long'].between(0.413, 0.444), 'buy_signal')
    disable('doge_jpy.short.bb_score_long_between_0p468_0p51', df_5min['bb_score_long'].between(0.468, 0.51), 'buy_signal')
    disable('doge_jpy.short.bb_score_long_between_0p565_0p605', df_5min['bb_score_long'].between(0.565, 0.605), 'buy_signal')
    disable('doge_jpy.short.rsi_score_long_between_0p13_0p222', df_5min['rsi_score_long'].between(0.13, 0.222), 'buy_signal')
    disable('doge_jpy.short.rsi_score_long_between_0p613_0p68', df_5min['rsi_score_long'].between(0.613, 0.68), 'buy_signal')

def apply_sol_jpy_exclusions(df_5min, disable, macd_scores=None):
    disable('sol_jpy.short.atr_score_long_between_0p0067_0p0366', df_5min['atr_score_long'].between(0.0067, 0.0366), 'buy_signal')
    disable('sol_jpy.long.atr_score_short_between_0p045_0p11', df_5min['atr_score_short'].between(0.045, 0.11), 'sell_signal')
    disable('sol_jpy.short.rsi_score_long_between_0p573_0p61', df_5min['rsi_score_long'].between(0.573, 0.61), 'buy_signal')
    disable('sol_jpy.short.rsi_score_long_gt_0p757', df_5min['rsi_score_long'] > 0.757, 'buy_signal')
    disable('sol_jpy.long.rsi_score_short_between_0p12_0p18', df_5min['rsi_score_short'].between(0.12, 0.18), 'sell_signal')
    disable('sol_jpy.short.cci_score_long_between_0p114_0p149', df_5min['cci_score_long'].between(0.114, 0.149), 'buy_signal')
    disable('sol_jpy.short.cci_score_long_between_0p17_0p264', df_5min['cci_score_long'].between(0.17, 0.264), 'buy_signal')
    disable('sol_jpy.short.adx_score_long_between_0p444_0p56', df_5min['adx_score_long'].between(0.444, 0.56), 'buy_signal')
    disable('sol_jpy.short.adx_score_long_between_0p2_0p25', df_5min['adx_score_long'].between(0.2, 0.25), 'buy_signal')
    disable('sol_jpy.long.adx_score_short_lt_0p15', df_5min['adx_score_short'] < 0.15, 'sell_signal')
    disable('sol_jpy.long.adx_score_short_gt_0p919', df_5min['adx_score_short'] > 0.919, 'sell_signal')
    disable('sol_jpy.long.cci_score_short_between_0p3_0p355', df_5min['cci_score_short'].between(0.3, 0.355), 'sell_signal')
    disable('sol_jpy.long.cci_score_short_between_0p428_0p496', df_5min['cci_score_short'].between(0.428, 0.496), 'sell_signal')
    disable('sol_jpy.short.bb_score_long_between_0p2_0p235', df_5min['bb_score_long'].between(0.2, 0.235), 'buy_signal')
    disable('sol_jpy.short.bb_score_long_between_0p425_0p49', df_5min['bb_score_long'].between(0.425, 0.49), 'buy_signal')
    disable('sol_jpy.long.bb_score_short_between_0p457_0p552', df_5min['bb_score_short'].between(0.457, 0.552), 'sell_signal')
    disable('sol_jpy.long.bb_score_short_gt_0p571', df_5min['bb_score_short'] > 0.571, 'sell_signal')
    disable('sol_jpy.short.ma_score_long_between_0p2_0p223', df_5min['ma_score_long'].between(0.2, 0.223), 'buy_signal')
    disable('sol_jpy.long.ma_score_short_between_0p0566_0p0848', df_5min['ma_score_short'].between(0.0566, 0.0848), 'sell_signal')

def apply_ada_jpy_exclusions(df_5min, disable, macd_scores=None):
    disable('ada_jpy.short.atr_score_long_between_0p475_0p59', df_5min['atr_score_long'].between(0.475, 0.59), 'buy_signal')
    disable('ada_jpy.long.atr_score_short_between_0p235_0p296', df_5min['atr_score_short'].between(0.235, 0.296), 'sell_signal')
    disable('ada_jpy.long.atr_score_short_between_0p38_0p527', df_5min['atr_score_short'].between(0.38, 0.527), 'sell_signal')
    disable('ada_jpy.short.adx_score_long_between_0p35_0p63', df_5min['adx_score_long'].between(0.35, 0.63), 'buy_signal')
    disable('ada_jpy.short.adx_score_long_between_0p8_0p95', df_5min['adx_score_long'].between(0.8, 0.95), 'buy_signal')
    disable('ada_jpy.long.adx_score_short_lt_0p0011', df_5min['adx_score_short'] < 0.0011, 'sell_signal')
    disable('ada_jpy.long.adx_score_short_between_0p108_0p188', df_5min['adx_score_short'].between(0.108, 0.188), 'sell_signal')
    disable('ada_jpy.long.adx_score_short_between_0p51_0p645', df_5min['adx_score_short'].between(0.51, 0.645), 'sell_signal')
    disable('ada_jpy.short.rsi_score_long_between_0p105_0p138', df_5min['rsi_score_long'].between(0.105, 0.138), 'buy_signal')
    disable('ada_jpy.short.rsi_score_long_between_0p233_0p286', df_5min['rsi_score_long'].between(0.233, 0.286), 'buy_signal')
    disable('ada_jpy.short.rsi_score_long_between_0p555_0p617', df_5min['rsi_score_long'].between(0.555, 0.617), 'buy_signal')
    disable('ada_jpy.short.rsi_score_long_between_0p691_0p743', df_5min['rsi_score_long'].between(0.691, 0.743), 'buy_signal')
    disable('ada_jpy.short.rsi_score_long_gt_0p768', df_5min['rsi_score_long'] > 0.768, 'buy_signal')
    disable('ada_jpy.long.rsi_score_short_between_0p247_0p372', df_5min['rsi_score_short'].between(0.247, 0.372), 'sell_signal')
    disable('ada_jpy.short.bb_score_long_between_0p315_0p37', df_5min['bb_score_long'].between(0.315, 0.37), 'buy_signal')
    disable('ada_jpy.long.bb_score_short_gt_0p534', df_5min['bb_score_short'] > 0.534, 'sell_signal')
    disable('ada_jpy.short.cci_score_long_gt_0p786', df_5min['cci_score_long'] > 0.786, 'buy_signal')
    disable('ada_jpy.short.cci_score_long_between_0p25_0p296', df_5min['cci_score_long'].between(0.25, 0.296), 'buy_signal')
    disable('ada_jpy.short.cci_score_long_between_0p33_0p36', df_5min['cci_score_long'].between(0.33, 0.36), 'buy_signal')
    disable('ada_jpy.short.cci_score_long_between_0p493_0p547', df_5min['cci_score_long'].between(0.493, 0.547), 'buy_signal')
    disable('ada_jpy.short.cci_score_long_between_0p57_0p616', df_5min['cci_score_long'].between(0.57, 0.616), 'buy_signal')
    disable('ada_jpy.long.cci_score_short_between_0p446_0p482', df_5min['cci_score_short'].between(0.446, 0.482), 'sell_signal')
    disable('ada_jpy.long.cci_score_short_between_0p6_0p685', df_5min['cci_score_short'].between(0.6, 0.685), 'sell_signal')
    disable('ada_jpy.long.cci_score_short_gt_0p786', df_5min['cci_score_short'] > 0.786, 'sell_signal')
    disable('ada_jpy.short.ma_score_long_between_0p13_0p145', df_5min['ma_score_long'].between(0.13, 0.145), 'buy_signal')
    disable('ada_jpy.short.ma_score_long_between_0p173_0p2', df_5min['ma_score_long'].between(0.173, 0.2), 'buy_signal')
    disable('ada_jpy.short.ma_score_long_between_0p215_0p33', df_5min['ma_score_long'].between(0.215, 0.33), 'buy_signal')
    disable('ada_jpy.long.ma_score_short_between_0p2_0p25', df_5min['ma_score_short'].between(0.2, 0.25), 'sell_signal')

def apply_ltc_jpy_exclusions(df_5min, disable, macd_scores=None):
    disable('ltc_jpy.short.atr_score_long_between_0p61_0p727', df_5min['atr_score_long'].between(0.61, 0.727), 'buy_signal')
    disable('ltc_jpy.short.cci_score_long_between_0p2_0p3', df_5min['cci_score_long'].between(0.2, 0.3), 'buy_signal')
    disable('ltc_jpy.short.cci_score_long_between_0p494_0p535', df_5min['cci_score_long'].between(0.494, 0.535), 'buy_signal')
    disable('ltc_jpy.short.cci_score_long_between_0p58_0p663', df_5min['cci_score_long'].between(0.58, 0.663), 'buy_signal')
    disable('ltc_jpy.short.cci_score_long_between_0p722_0p765', df_5min['cci_score_long'].between(0.722, 0.765), 'buy_signal')
    disable('ltc_jpy.long.cci_score_short_between_0p215_0p255', df_5min['cci_score_short'].between(0.215, 0.255), 'sell_signal')
    disable('ltc_jpy.long.cci_score_short_lt_0p12', df_5min['cci_score_short'] < 0.12, 'sell_signal')
    disable('ltc_jpy.long.atr_score_short_between_0p11_0p225', df_5min['atr_score_short'].between(0.11, 0.225), 'sell_signal')
    disable('ltc_jpy.long.atr_score_short_between_0p239_0p408', df_5min['atr_score_short'].between(0.239, 0.408), 'sell_signal')
    disable('ltc_jpy.short.bb_score_long_between_0p143_0p305', df_5min['bb_score_long'].between(0.143, 0.305), 'buy_signal')
    disable('ltc_jpy.short.bb_score_long_between_0p4_0p409', df_5min['bb_score_long'].between(0.4, 0.409), 'buy_signal')
    disable('ltc_jpy.short.bb_score_long_between_0p503_0p554', df_5min['bb_score_long'].between(0.503, 0.554), 'buy_signal')
    disable('ltc_jpy.short.bb_score_long_gt_0p686', df_5min['bb_score_long'] > 0.686, 'buy_signal')
    disable('ltc_jpy.long.bb_score_short_between_0p566_0p72', df_5min['bb_score_short'].between(0.566, 0.72), 'sell_signal')
    disable('ltc_jpy.short.ma_score_long_between_0p165_0p184', df_5min['ma_score_long'].between(0.165, 0.184), 'buy_signal')
    disable('ltc_jpy.long.ma_score_short_between_0p0369_0p0806', df_5min['ma_score_short'].between(0.0369, 0.0806), 'sell_signal')
    disable('ltc_jpy.long.ma_score_short_between_0p13_0p162', df_5min['ma_score_short'].between(0.13, 0.162), 'sell_signal')
    disable('ltc_jpy.long.ma_score_short_gt_0p25', df_5min['ma_score_short'] > 0.25, 'sell_signal')
    disable('ltc_jpy.short.adx_score_long_between_0p321_0p395', df_5min['adx_score_long'].between(0.321, 0.395), 'buy_signal')
    disable('ltc_jpy.short.adx_score_long_between_0p468_0p562', df_5min['adx_score_long'].between(0.468, 0.562), 'buy_signal')
    disable('ltc_jpy.long.adx_score_short_between_0p11_0p145', df_5min['adx_score_short'].between(0.11, 0.145), 'sell_signal')
    disable('ltc_jpy.long.adx_score_short_between_0p217_0p305', df_5min['adx_score_short'].between(0.217, 0.305), 'sell_signal')

def apply_eth_jpy_exclusions(df_5min, disable, macd_scores=None):
    disable('eth_jpy.long.bb_score_short_between_0p422_0p445', df_5min['bb_score_short'].between(0.422, 0.445), 'sell_signal')
    disable('eth_jpy.long.bb_score_short_gt_0p551', df_5min['bb_score_short'] > 0.551, 'sell_signal')
    disable('eth_jpy.short.mfi_score_long_between_0p27_0p29', df_5min['mfi_score_long'].between(0.27, 0.29), 'buy_signal')
    disable('eth_jpy.long.mfi_score_short_between_0p285_0p31', df_5min['mfi_score_short'].between(0.285, 0.31), 'sell_signal')
    disable('eth_jpy.short.ma_score_long_between_0p0758_0p09', df_5min['ma_score_long'].between(0.0758, 0.09), 'buy_signal')
    disable('eth_jpy.long.ma_score_short_between_0p15_0p17', df_5min['ma_score_short'].between(0.15, 0.17), 'sell_signal')
    disable('eth_jpy.short.atr_score_long_between_0p712_0p952', df_5min['atr_score_long'].between(0.712, 0.952), 'buy_signal')
    disable('eth_jpy.short.adx_score_long_between_0p4_0p5', df_5min['adx_score_long'].between(0.4, 0.5), 'buy_signal')
    disable('eth_jpy.long.mfi_score_short_gt_0p54', df_5min['mfi_score_short'] > 0.54, 'sell_signal')

def apply_xrp_jpy_exclusions(df_5min, disable, macd_scores=None):
    disable('xrp_jpy.short.atr_score_long_between_0p15_0p228', df_5min['atr_score_long'].between(0.15, 0.228), 'buy_signal')
    disable('xrp_jpy.long.atr_score_short_between_0p013_0p124', df_5min['atr_score_short'].between(0.013, 0.124), 'sell_signal')
    disable('xrp_jpy.long.atr_score_short_between_0p93_0p989', df_5min['atr_score_short'].between(0.93, 0.989), 'sell_signal')
    disable('xrp_jpy.short.rsi_score_long_between_0p31_0p42', df_5min['rsi_score_long'].between(0.31, 0.42), 'buy_signal')
    disable('xrp_jpy.short.rsi_score_long_between_0p575_0p612', df_5min['rsi_score_long'].between(0.575, 0.612), 'buy_signal')
    disable('xrp_jpy.short.rsi_score_long_gt_0p643', df_5min['rsi_score_long'] > 0.643, 'buy_signal')
    disable('xrp_jpy.long.rsi_score_short_between_0p228_0p5', df_5min['rsi_score_short'].between(0.228, 0.5), 'sell_signal')
    disable('xrp_jpy.long.rsi_score_short_between_0p572_0p593', df_5min['rsi_score_short'].between(0.572, 0.593), 'sell_signal')
    disable('xrp_jpy.long.rsi_score_short_between_0p702_0p724', df_5min['rsi_score_short'].between(0.702, 0.724), 'sell_signal')
    disable('xrp_jpy.short.mfi_score_long_between_0p48_0p54', df_5min['mfi_score_long'].between(0.48, 0.54), 'buy_signal')
    disable('xrp_jpy.short.cci_score_long_between_0p0178_0p121', df_5min['cci_score_long'].between(0.0178, 0.121), 'buy_signal')
    disable('xrp_jpy.long.cci_score_short_lt_0p084', df_5min['cci_score_short'] < 0.084, 'sell_signal')
    disable('xrp_jpy.long.cci_score_short_between_0p61_0p69', df_5min['cci_score_short'].between(0.61, 0.69), 'sell_signal')
    disable('xrp_jpy.short.adx_score_long_between_0p0348_0p1', df_5min['adx_score_long'].between(0.0348, 0.1), 'buy_signal')
    disable('xrp_jpy.short.adx_score_long_between_0p382_0p481', df_5min['adx_score_long'].between(0.382, 0.481), 'buy_signal')
    disable('xrp_jpy.short.adx_score_long_between_0p66_0p78', df_5min['adx_score_long'].between(0.66, 0.78), 'buy_signal')
    disable('xrp_jpy.long.adx_score_short_lt_0p155', df_5min['adx_score_short'] < 0.155, 'sell_signal')
    disable('xrp_jpy.long.adx_score_short_between_0p221_0p306', df_5min['adx_score_short'].between(0.221, 0.306), 'sell_signal')
    disable('xrp_jpy.long.adx_score_short_between_0p7_0p763', df_5min['adx_score_short'].between(0.7, 0.763), 'sell_signal')
    disable('xrp_jpy.short.ma_score_long_between_0p175_0p22', df_5min['ma_score_long'].between(0.175, 0.22), 'buy_signal')
    disable('xrp_jpy.short.ma_score_long_gt_0p293', df_5min['ma_score_long'] > 0.293, 'buy_signal')
    disable('xrp_jpy.short.bb_score_long_between_0p251_0p278', df_5min['bb_score_long'].between(0.251, 0.278), 'buy_signal')
    disable('xrp_jpy.short.bb_score_long_between_0p478_0p573', df_5min['bb_score_long'].between(0.478, 0.573), 'buy_signal')
    disable('xrp_jpy.short.bb_score_long_between_0p67_0p896', df_5min['bb_score_long'].between(0.67, 0.896), 'buy_signal')
    disable('xrp_jpy.long.bb_score_short_gt_0p78', df_5min['bb_score_short'] > 0.78, 'sell_signal')

def apply_final_exclusions(df_5min, disable, macd_scores=None):
    if 'macd_score_long' in df_5min.columns:
        macd_long = df_5min['macd_score_long']
        blocked_long = (macd_long >= 0.5) & (macd_long < 0.8)
        disable('final.long.macd_middle_band', blocked_long, 'sell_signal')
    if {'macd_score_long', 'adx_score_long'}.issubset(df_5min.columns):
        macd_long = df_5min['macd_score_long'].fillna(0)
        adx_score_long = df_5min['adx_score_long'].fillna(0)
        overheated_long = (macd_long >= 0.8) & (adx_score_long >= 0.1)
        disable('final.long.macd_adx_overheated', overheated_long, 'sell_signal')
    if 'EMA_long' in df_5min.columns and len(df_5min) > 1:
        prev_price = df_5min['close'].shift(1)
        prev_ma = df_5min['EMA_long'].shift(1)
        window = 2
        buy_mask = (prev_price <= prev_ma).rolling(window).apply(lambda x: x.all(), raw=True).astype(bool)
        disable('final.short.previous_prices_below_ema', buy_mask, 'buy_signal')
        sell_mask = (prev_price >= prev_ma).rolling(window).apply(lambda x: x.all(), raw=True).astype(bool)
        disable('final.long.previous_prices_above_ema', sell_mask, 'sell_signal')
    disable('final.both.macd_not_ready', ~macd_scores['macd_score_ready'], ['buy_signal', 'sell_signal'])

SYMBOL_EXCLUSIONS = {'bcc_jpy': apply_bcc_jpy_exclusions, 'doge_jpy': apply_doge_jpy_exclusions, 'sol_jpy': apply_sol_jpy_exclusions, 'ada_jpy': apply_ada_jpy_exclusions, 'ltc_jpy': apply_ltc_jpy_exclusions, 'eth_jpy': apply_eth_jpy_exclusions, 'xrp_jpy': apply_xrp_jpy_exclusions}

RULE_INVENTORY = ({'id': 'common.long.rsi_cci_required', 'condition': '~sell_filter', 'target': "'sell_signal'"},
 {'id': 'common.long.adx_overheated', 'condition': 'adx >= 50', 'target': "'sell_signal'"},
 {'id': 'common.long.multiple_overheated_scores',
  'condition': 'overheat_count >= 2',
  'target': "'sell_signal'"},
 {'id': 'common.short.atr_adx_required', 'condition': '~buy_filter', 'target': "'buy_signal'"},
 {'id': 'common.short.macd_support_required', 'condition': 'macd_short < 0.5', 'target': "'buy_signal'"},
 {'id': 'bcc_jpy.short.adx_score_long_lt_0p00435',
  'condition': "df_5min['adx_score_long'] < 0.00435",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.short.rsi_score_long_between_0p408_0p454',
  'condition': "df_5min['rsi_score_long'].between(0.408, 0.454)",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.long.cci_score_short_between_0p079_0p136',
  'condition': "df_5min['cci_score_short'].between(0.079, 0.136)",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.long.cci_score_short_between_0p226_0p254',
  'condition': "df_5min['cci_score_short'].between(0.226, 0.254)",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.long.cci_score_short_between_0p278_0p337',
  'condition': "df_5min['cci_score_short'].between(0.278, 0.337)",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.short.bb_score_long_between_0p4_0p48',
  'condition': "df_5min['bb_score_long'].between(0.4, 0.48)",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.short.mfi_score_long_between_0p1_0p154',
  'condition': "df_5min['mfi_score_long'].between(0.1, 0.154)",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.short.mfi_score_long_between_0p456_0p536',
  'condition': "df_5min['mfi_score_long'].between(0.456, 0.536)",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.short.mfi_score_long_between_0p565_0p64',
  'condition': "df_5min['mfi_score_long'].between(0.565, 0.64)",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.short.mfi_score_long_gt_0p79',
  'condition': "df_5min['mfi_score_long'] > 0.79",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.long.mfi_score_short_between_0p391_0p431',
  'condition': "df_5min['mfi_score_short'].between(0.391, 0.431)",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.long.mfi_score_short_between_0p657_0p751',
  'condition': "df_5min['mfi_score_short'].between(0.657, 0.751)",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.short.rsi_score_long_between_0p475_0p57',
  'condition': "df_5min['rsi_score_long'].between(0.475, 0.57)",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.long.rsi_score_short_between_0p205_0p237',
  'condition': "df_5min['rsi_score_short'].between(0.205, 0.237)",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.long.rsi_score_short_between_0p33_0p42',
  'condition': "df_5min['rsi_score_short'].between(0.33, 0.42)",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.long.rsi_score_short_between_0p556_0p645',
  'condition': "df_5min['rsi_score_short'].between(0.556, 0.645)",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.short.cci_score_long_between_0p14_0p175',
  'condition': "df_5min['cci_score_long'].between(0.14, 0.175)",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.long.adx_score_short_lt_0p0594',
  'condition': "df_5min['adx_score_short'] < 0.0594",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.short.ma_score_long_between_0p0367_0p0546',
  'condition': "df_5min['ma_score_long'].between(0.0367, 0.0546)",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.short.ma_score_long_between_0p155_0p173',
  'condition': "df_5min['ma_score_long'].between(0.155, 0.173)",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.short.ma_score_long_between_0p186_0p222',
  'condition': "df_5min['ma_score_long'].between(0.186, 0.222)",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.long.ma_score_short_between_0p129_0p152',
  'condition': "df_5min['ma_score_short'].between(0.129, 0.152)",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.short.bb_score_long_gt_0p75',
  'condition': "df_5min['bb_score_long'] > 0.75",
  'target': "'buy_signal'"},
 {'id': 'bcc_jpy.long.bb_score_short_gt_0p74',
  'condition': "df_5min['bb_score_short'] > 0.74",
  'target': "'sell_signal'"},
 {'id': 'bcc_jpy.short.atr_score_long_between_0p675_0p95',
  'condition': "df_5min['atr_score_long'].between(0.675, 0.95)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.long.atr_score_short_between_0p0385_0p15',
  'condition': "df_5min['atr_score_short'].between(0.0385, 0.15)",
  'target': "'sell_signal'"},
 {'id': 'doge_jpy.short.adx_score_long_between_0p625_0p662',
  'condition': "df_5min['adx_score_long'].between(0.625, 0.662)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.long.adx_score_short_lt_0p03741',
  'condition': "df_5min['adx_score_short'] < 0.03741",
  'target': "'sell_signal'"},
 {'id': 'doge_jpy.long.adx_score_short_between_0p1_0p18',
  'condition': "df_5min['adx_score_short'].between(0.1, 0.18)",
  'target': "'sell_signal'"},
 {'id': 'doge_jpy.long.adx_score_short_between_0p228_0p297',
  'condition': "df_5min['adx_score_short'].between(0.228, 0.297)",
  'target': "'sell_signal'"},
 {'id': 'doge_jpy.long.adx_score_short_between_0p33_0p382',
  'condition': "df_5min['adx_score_short'].between(0.33, 0.382)",
  'target': "'sell_signal'"},
 {'id': 'doge_jpy.long.adx_score_short_between_0p437_0p582',
  'condition': "df_5min['adx_score_short'].between(0.437, 0.582)",
  'target': "'sell_signal'"},
 {'id': 'doge_jpy.long.adx_score_short_between_0p822_0p826',
  'condition': "df_5min['adx_score_short'].between(0.822, 0.826)",
  'target': "'sell_signal'"},
 {'id': 'doge_jpy.short.ma_score_long_between_0p151_0p165',
  'condition': "df_5min['ma_score_long'].between(0.151, 0.165)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.long.ma_score_short_between_0p191_0p225',
  'condition': "df_5min['ma_score_short'].between(0.191, 0.225)",
  'target': "'sell_signal'"},
 {'id': 'doge_jpy.short.cci_score_long_between_0p553_0p606',
  'condition': "df_5min['cci_score_long'].between(0.553, 0.606)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.short.cci_score_long_between_0p715_0p845',
  'condition': "df_5min['cci_score_long'].between(0.715, 0.845)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.long.cci_score_short_gt_0p867',
  'condition': "df_5min['cci_score_short'] > 0.867",
  'target': "'sell_signal'"},
 {'id': 'doge_jpy.long.cci_score_short_between_0p315_0p377',
  'condition': "df_5min['cci_score_short'].between(0.315, 0.377)",
  'target': "'sell_signal'"},
 {'id': 'doge_jpy.short.adx_score_long_gt_0p997',
  'condition': "df_5min['adx_score_long'] > 0.997",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.short.bb_score_long_between_0p143_0p21',
  'condition': "df_5min['bb_score_long'].between(0.143, 0.21)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.short.bb_score_long_between_0p35_0p375',
  'condition': "df_5min['bb_score_long'].between(0.35, 0.375)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.short.bb_score_long_between_0p413_0p444',
  'condition': "df_5min['bb_score_long'].between(0.413, 0.444)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.short.bb_score_long_between_0p468_0p51',
  'condition': "df_5min['bb_score_long'].between(0.468, 0.51)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.short.bb_score_long_between_0p565_0p605',
  'condition': "df_5min['bb_score_long'].between(0.565, 0.605)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.short.rsi_score_long_between_0p13_0p222',
  'condition': "df_5min['rsi_score_long'].between(0.13, 0.222)",
  'target': "'buy_signal'"},
 {'id': 'doge_jpy.short.rsi_score_long_between_0p613_0p68',
  'condition': "df_5min['rsi_score_long'].between(0.613, 0.68)",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.short.atr_score_long_between_0p0067_0p0366',
  'condition': "df_5min['atr_score_long'].between(0.0067, 0.0366)",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.long.atr_score_short_between_0p045_0p11',
  'condition': "df_5min['atr_score_short'].between(0.045, 0.11)",
  'target': "'sell_signal'"},
 {'id': 'sol_jpy.short.rsi_score_long_between_0p573_0p61',
  'condition': "df_5min['rsi_score_long'].between(0.573, 0.61)",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.short.rsi_score_long_gt_0p757',
  'condition': "df_5min['rsi_score_long'] > 0.757",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.long.rsi_score_short_between_0p12_0p18',
  'condition': "df_5min['rsi_score_short'].between(0.12, 0.18)",
  'target': "'sell_signal'"},
 {'id': 'sol_jpy.short.cci_score_long_between_0p114_0p149',
  'condition': "df_5min['cci_score_long'].between(0.114, 0.149)",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.short.cci_score_long_between_0p17_0p264',
  'condition': "df_5min['cci_score_long'].between(0.17, 0.264)",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.short.adx_score_long_between_0p444_0p56',
  'condition': "df_5min['adx_score_long'].between(0.444, 0.56)",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.short.adx_score_long_between_0p2_0p25',
  'condition': "df_5min['adx_score_long'].between(0.2, 0.25)",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.long.adx_score_short_lt_0p15',
  'condition': "df_5min['adx_score_short'] < 0.15",
  'target': "'sell_signal'"},
 {'id': 'sol_jpy.long.adx_score_short_gt_0p919',
  'condition': "df_5min['adx_score_short'] > 0.919",
  'target': "'sell_signal'"},
 {'id': 'sol_jpy.long.cci_score_short_between_0p3_0p355',
  'condition': "df_5min['cci_score_short'].between(0.3, 0.355)",
  'target': "'sell_signal'"},
 {'id': 'sol_jpy.long.cci_score_short_between_0p428_0p496',
  'condition': "df_5min['cci_score_short'].between(0.428, 0.496)",
  'target': "'sell_signal'"},
 {'id': 'sol_jpy.short.bb_score_long_between_0p2_0p235',
  'condition': "df_5min['bb_score_long'].between(0.2, 0.235)",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.short.bb_score_long_between_0p425_0p49',
  'condition': "df_5min['bb_score_long'].between(0.425, 0.49)",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.long.bb_score_short_between_0p457_0p552',
  'condition': "df_5min['bb_score_short'].between(0.457, 0.552)",
  'target': "'sell_signal'"},
 {'id': 'sol_jpy.long.bb_score_short_gt_0p571',
  'condition': "df_5min['bb_score_short'] > 0.571",
  'target': "'sell_signal'"},
 {'id': 'sol_jpy.short.ma_score_long_between_0p2_0p223',
  'condition': "df_5min['ma_score_long'].between(0.2, 0.223)",
  'target': "'buy_signal'"},
 {'id': 'sol_jpy.long.ma_score_short_between_0p0566_0p0848',
  'condition': "df_5min['ma_score_short'].between(0.0566, 0.0848)",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.short.atr_score_long_between_0p475_0p59',
  'condition': "df_5min['atr_score_long'].between(0.475, 0.59)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.long.atr_score_short_between_0p235_0p296',
  'condition': "df_5min['atr_score_short'].between(0.235, 0.296)",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.long.atr_score_short_between_0p38_0p527',
  'condition': "df_5min['atr_score_short'].between(0.38, 0.527)",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.short.adx_score_long_between_0p35_0p63',
  'condition': "df_5min['adx_score_long'].between(0.35, 0.63)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.adx_score_long_between_0p8_0p95',
  'condition': "df_5min['adx_score_long'].between(0.8, 0.95)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.long.adx_score_short_lt_0p0011',
  'condition': "df_5min['adx_score_short'] < 0.0011",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.long.adx_score_short_between_0p108_0p188',
  'condition': "df_5min['adx_score_short'].between(0.108, 0.188)",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.long.adx_score_short_between_0p51_0p645',
  'condition': "df_5min['adx_score_short'].between(0.51, 0.645)",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.short.rsi_score_long_between_0p105_0p138',
  'condition': "df_5min['rsi_score_long'].between(0.105, 0.138)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.rsi_score_long_between_0p233_0p286',
  'condition': "df_5min['rsi_score_long'].between(0.233, 0.286)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.rsi_score_long_between_0p555_0p617',
  'condition': "df_5min['rsi_score_long'].between(0.555, 0.617)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.rsi_score_long_between_0p691_0p743',
  'condition': "df_5min['rsi_score_long'].between(0.691, 0.743)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.rsi_score_long_gt_0p768',
  'condition': "df_5min['rsi_score_long'] > 0.768",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.long.rsi_score_short_between_0p247_0p372',
  'condition': "df_5min['rsi_score_short'].between(0.247, 0.372)",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.short.bb_score_long_between_0p315_0p37',
  'condition': "df_5min['bb_score_long'].between(0.315, 0.37)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.long.bb_score_short_gt_0p534',
  'condition': "df_5min['bb_score_short'] > 0.534",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.short.cci_score_long_gt_0p786',
  'condition': "df_5min['cci_score_long'] > 0.786",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.cci_score_long_between_0p25_0p296',
  'condition': "df_5min['cci_score_long'].between(0.25, 0.296)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.cci_score_long_between_0p33_0p36',
  'condition': "df_5min['cci_score_long'].between(0.33, 0.36)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.cci_score_long_between_0p493_0p547',
  'condition': "df_5min['cci_score_long'].between(0.493, 0.547)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.cci_score_long_between_0p57_0p616',
  'condition': "df_5min['cci_score_long'].between(0.57, 0.616)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.long.cci_score_short_between_0p446_0p482',
  'condition': "df_5min['cci_score_short'].between(0.446, 0.482)",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.long.cci_score_short_between_0p6_0p685',
  'condition': "df_5min['cci_score_short'].between(0.6, 0.685)",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.long.cci_score_short_gt_0p786',
  'condition': "df_5min['cci_score_short'] > 0.786",
  'target': "'sell_signal'"},
 {'id': 'ada_jpy.short.ma_score_long_between_0p13_0p145',
  'condition': "df_5min['ma_score_long'].between(0.13, 0.145)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.ma_score_long_between_0p173_0p2',
  'condition': "df_5min['ma_score_long'].between(0.173, 0.2)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.short.ma_score_long_between_0p215_0p33',
  'condition': "df_5min['ma_score_long'].between(0.215, 0.33)",
  'target': "'buy_signal'"},
 {'id': 'ada_jpy.long.ma_score_short_between_0p2_0p25',
  'condition': "df_5min['ma_score_short'].between(0.2, 0.25)",
  'target': "'sell_signal'"},
 {'id': 'ltc_jpy.short.atr_score_long_between_0p61_0p727',
  'condition': "df_5min['atr_score_long'].between(0.61, 0.727)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.short.cci_score_long_between_0p2_0p3',
  'condition': "df_5min['cci_score_long'].between(0.2, 0.3)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.short.cci_score_long_between_0p494_0p535',
  'condition': "df_5min['cci_score_long'].between(0.494, 0.535)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.short.cci_score_long_between_0p58_0p663',
  'condition': "df_5min['cci_score_long'].between(0.58, 0.663)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.short.cci_score_long_between_0p722_0p765',
  'condition': "df_5min['cci_score_long'].between(0.722, 0.765)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.long.cci_score_short_between_0p215_0p255',
  'condition': "df_5min['cci_score_short'].between(0.215, 0.255)",
  'target': "'sell_signal'"},
 {'id': 'ltc_jpy.long.cci_score_short_lt_0p12',
  'condition': "df_5min['cci_score_short'] < 0.12",
  'target': "'sell_signal'"},
 {'id': 'ltc_jpy.long.atr_score_short_between_0p11_0p225',
  'condition': "df_5min['atr_score_short'].between(0.11, 0.225)",
  'target': "'sell_signal'"},
 {'id': 'ltc_jpy.long.atr_score_short_between_0p239_0p408',
  'condition': "df_5min['atr_score_short'].between(0.239, 0.408)",
  'target': "'sell_signal'"},
 {'id': 'ltc_jpy.short.bb_score_long_between_0p143_0p305',
  'condition': "df_5min['bb_score_long'].between(0.143, 0.305)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.short.bb_score_long_between_0p4_0p409',
  'condition': "df_5min['bb_score_long'].between(0.4, 0.409)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.short.bb_score_long_between_0p503_0p554',
  'condition': "df_5min['bb_score_long'].between(0.503, 0.554)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.short.bb_score_long_gt_0p686',
  'condition': "df_5min['bb_score_long'] > 0.686",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.long.bb_score_short_between_0p566_0p72',
  'condition': "df_5min['bb_score_short'].between(0.566, 0.72)",
  'target': "'sell_signal'"},
 {'id': 'ltc_jpy.short.ma_score_long_between_0p165_0p184',
  'condition': "df_5min['ma_score_long'].between(0.165, 0.184)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.long.ma_score_short_between_0p0369_0p0806',
  'condition': "df_5min['ma_score_short'].between(0.0369, 0.0806)",
  'target': "'sell_signal'"},
 {'id': 'ltc_jpy.long.ma_score_short_between_0p13_0p162',
  'condition': "df_5min['ma_score_short'].between(0.13, 0.162)",
  'target': "'sell_signal'"},
 {'id': 'ltc_jpy.long.ma_score_short_gt_0p25',
  'condition': "df_5min['ma_score_short'] > 0.25",
  'target': "'sell_signal'"},
 {'id': 'ltc_jpy.short.adx_score_long_between_0p321_0p395',
  'condition': "df_5min['adx_score_long'].between(0.321, 0.395)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.short.adx_score_long_between_0p468_0p562',
  'condition': "df_5min['adx_score_long'].between(0.468, 0.562)",
  'target': "'buy_signal'"},
 {'id': 'ltc_jpy.long.adx_score_short_between_0p11_0p145',
  'condition': "df_5min['adx_score_short'].between(0.11, 0.145)",
  'target': "'sell_signal'"},
 {'id': 'ltc_jpy.long.adx_score_short_between_0p217_0p305',
  'condition': "df_5min['adx_score_short'].between(0.217, 0.305)",
  'target': "'sell_signal'"},
 {'id': 'eth_jpy.long.bb_score_short_between_0p422_0p445',
  'condition': "df_5min['bb_score_short'].between(0.422, 0.445)",
  'target': "'sell_signal'"},
 {'id': 'eth_jpy.long.bb_score_short_gt_0p551',
  'condition': "df_5min['bb_score_short'] > 0.551",
  'target': "'sell_signal'"},
 {'id': 'eth_jpy.short.mfi_score_long_between_0p27_0p29',
  'condition': "df_5min['mfi_score_long'].between(0.27, 0.29)",
  'target': "'buy_signal'"},
 {'id': 'eth_jpy.long.mfi_score_short_between_0p285_0p31',
  'condition': "df_5min['mfi_score_short'].between(0.285, 0.31)",
  'target': "'sell_signal'"},
 {'id': 'eth_jpy.short.ma_score_long_between_0p0758_0p09',
  'condition': "df_5min['ma_score_long'].between(0.0758, 0.09)",
  'target': "'buy_signal'"},
 {'id': 'eth_jpy.long.ma_score_short_between_0p15_0p17',
  'condition': "df_5min['ma_score_short'].between(0.15, 0.17)",
  'target': "'sell_signal'"},
 {'id': 'eth_jpy.short.atr_score_long_between_0p712_0p952',
  'condition': "df_5min['atr_score_long'].between(0.712, 0.952)",
  'target': "'buy_signal'"},
 {'id': 'eth_jpy.short.adx_score_long_between_0p4_0p5',
  'condition': "df_5min['adx_score_long'].between(0.4, 0.5)",
  'target': "'buy_signal'"},
 {'id': 'eth_jpy.long.mfi_score_short_gt_0p54',
  'condition': "df_5min['mfi_score_short'] > 0.54",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.short.atr_score_long_between_0p15_0p228',
  'condition': "df_5min['atr_score_long'].between(0.15, 0.228)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.long.atr_score_short_between_0p013_0p124',
  'condition': "df_5min['atr_score_short'].between(0.013, 0.124)",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.long.atr_score_short_between_0p93_0p989',
  'condition': "df_5min['atr_score_short'].between(0.93, 0.989)",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.short.rsi_score_long_between_0p31_0p42',
  'condition': "df_5min['rsi_score_long'].between(0.31, 0.42)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.short.rsi_score_long_between_0p575_0p612',
  'condition': "df_5min['rsi_score_long'].between(0.575, 0.612)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.short.rsi_score_long_gt_0p643',
  'condition': "df_5min['rsi_score_long'] > 0.643",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.long.rsi_score_short_between_0p228_0p5',
  'condition': "df_5min['rsi_score_short'].between(0.228, 0.5)",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.long.rsi_score_short_between_0p572_0p593',
  'condition': "df_5min['rsi_score_short'].between(0.572, 0.593)",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.long.rsi_score_short_between_0p702_0p724',
  'condition': "df_5min['rsi_score_short'].between(0.702, 0.724)",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.short.mfi_score_long_between_0p48_0p54',
  'condition': "df_5min['mfi_score_long'].between(0.48, 0.54)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.short.cci_score_long_between_0p0178_0p121',
  'condition': "df_5min['cci_score_long'].between(0.0178, 0.121)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.long.cci_score_short_lt_0p084',
  'condition': "df_5min['cci_score_short'] < 0.084",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.long.cci_score_short_between_0p61_0p69',
  'condition': "df_5min['cci_score_short'].between(0.61, 0.69)",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.short.adx_score_long_between_0p0348_0p1',
  'condition': "df_5min['adx_score_long'].between(0.0348, 0.1)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.short.adx_score_long_between_0p382_0p481',
  'condition': "df_5min['adx_score_long'].between(0.382, 0.481)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.short.adx_score_long_between_0p66_0p78',
  'condition': "df_5min['adx_score_long'].between(0.66, 0.78)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.long.adx_score_short_lt_0p155',
  'condition': "df_5min['adx_score_short'] < 0.155",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.long.adx_score_short_between_0p221_0p306',
  'condition': "df_5min['adx_score_short'].between(0.221, 0.306)",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.long.adx_score_short_between_0p7_0p763',
  'condition': "df_5min['adx_score_short'].between(0.7, 0.763)",
  'target': "'sell_signal'"},
 {'id': 'xrp_jpy.short.ma_score_long_between_0p175_0p22',
  'condition': "df_5min['ma_score_long'].between(0.175, 0.22)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.short.ma_score_long_gt_0p293',
  'condition': "df_5min['ma_score_long'] > 0.293",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.short.bb_score_long_between_0p251_0p278',
  'condition': "df_5min['bb_score_long'].between(0.251, 0.278)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.short.bb_score_long_between_0p478_0p573',
  'condition': "df_5min['bb_score_long'].between(0.478, 0.573)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.short.bb_score_long_between_0p67_0p896',
  'condition': "df_5min['bb_score_long'].between(0.67, 0.896)",
  'target': "'buy_signal'"},
 {'id': 'xrp_jpy.long.bb_score_short_gt_0p78',
  'condition': "df_5min['bb_score_short'] > 0.78",
  'target': "'sell_signal'"},
 {'id': 'final.long.macd_middle_band', 'condition': 'blocked_long', 'target': "'sell_signal'"},
 {'id': 'final.long.macd_adx_overheated', 'condition': 'overheated_long', 'target': "'sell_signal'"},
 {'id': 'final.short.previous_prices_below_ema', 'condition': 'buy_mask', 'target': "'buy_signal'"},
 {'id': 'final.long.previous_prices_above_ema', 'condition': 'sell_mask', 'target': "'sell_signal'"},
 {'id': 'final.both.macd_not_ready',
  'condition': "~macd_scores['macd_score_ready']",
  'target': "['buy_signal', 'sell_signal']"})


def apply_entry_exclusions(frame, symbol, *, static_rules, macd_ready, sim_rules=None,
                           skip_symbol_longs=False):
    """Mutate only existing signal columns; return bounded, JSON-safe evidence.

    matched counts include overlap; disabled counts are incremental in rule order.
    Tail entries describe the last three supplied rows, not necessarily closed bars.
    """
    audit = {"version": "legacy_filters_v1", "symbol": symbol, "rules": [], "tail": []}
    def disable(rule_id, mask, columns):
        targets = [columns] if isinstance(columns, str) else columns
        if skip_symbol_longs and rule_id.startswith(symbol + '.'):
            targets = [target for target in targets if target != 'sell_signal']
            if not targets:
                return
            columns = targets[0] if len(targets) == 1 else targets
        before = frame[targets].copy()
        frame.loc[mask, columns] = False
        matched = mask.fillna(False)
        audit["rules"].append({"id": rule_id, "matched_rows": int(matched.sum()),
                               "disabled_signals": int((before & ~frame[targets]).sum().sum()),
                               "tail_matches": [bool(v) for v in matched.iloc[-3:]]})
    apply_common_exclusions(frame, disable, symbol)
    if static_rules:
        apply = SYMBOL_EXCLUSIONS.get(symbol)
        if apply is not None:
            apply(frame, disable)
    elif sim_rules is not None:
        before = frame[["buy_signal", "sell_signal"]].copy()
        sim_rules(frame)
        # Dynamic DB rules retain their original implementation and order.
        changed = (before & ~frame[["buy_signal", "sell_signal"]]).any(axis=1)
        audit["rules"].append({"id": "simulation.database_rules", "matched_rows": None,
                               "disabled_signals": int((before & ~frame[["buy_signal", "sell_signal"]]).sum().sum()),
                               "tail_matches": [bool(v) for v in changed.iloc[-3:]]})
    apply_final_exclusions(frame, disable, {"macd_score_ready": macd_ready})
    for offset in range(max(0, len(frame)-3), len(frame)):
        row = frame.iloc[offset]
        tail_index = offset-max(0, len(frame)-3)
        audit["tail"].append({"timestamp": str(row.get("timestamp", frame.index[offset])),
                              "short_allowed": bool(row["buy_signal"]),
                              "long_allowed": bool(row["sell_signal"]),
                              "matched_rules": [r["id"] for r in audit["rules"] if r["tail_matches"][tail_index]]})
    return audit


def add_long_entry_candidates(frame, symbol, *, static_rules, sell_threshold):
    """Separate admission signals; legacy signals remain the exit/shadow inputs."""
    frame['entry_long_signal'] = False
    frame['entry_long_ema25_rising'] = False
    required = {'sell_score_scaled', 'macd_score_ready', 'EMA_long', 'timestamp'}
    if frame.empty or not static_rules or not required.issubset(frame.columns):
        return
    candidate = frame.copy()
    candidate['sell_signal'] = candidate['sell_score_scaled'].ge(sell_threshold)
    apply_entry_exclusions(candidate, symbol, static_rules=True,
                           macd_ready=candidate['macd_score_ready'],
                           skip_symbol_longs=True)
    frame['entry_long_signal'] = candidate['sell_signal'].astype(bool)
    ema = pd.to_numeric(frame['EMA_long'], errors='coerce')
    prior = ema.shift(4)
    times = pd.to_datetime(frame['timestamp'], errors='coerce', utc=True)
    contiguous = times.diff().eq(pd.Timedelta(minutes=15)).rolling(4, min_periods=4).sum().eq(4)
    frame['entry_long_ema25_rising'] = (
        np.isfinite(ema) & np.isfinite(prior) & ema.gt(0) & prior.gt(0)
        & ema.gt(prior) & contiguous
    )
