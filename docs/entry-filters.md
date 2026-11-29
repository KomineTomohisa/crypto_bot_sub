# エントリーフィルターの構成と判定理由

売買条件を変えずに160個の除外を抽出。適用順は共通→銘柄別（LIVE/バックテスト）またはDBルール（SIM）→最終判定。buy_signalはショート、sell_signalはロング。総合スコアの閾値・2本の確定足確認・注文・決済条件は変更しない。

共通条件は、ロングのCCI・RSI条件、対象銘柄のADX過熱と複数指標過熱、ショートのATR・ADX条件とMACD支持。最終条件は、ロングMACDの中間帯除外と過熱除外、直前2本の価格とEMAによる制限、MACDの計算準備状態。各関数内のfillna値とbetweenの両端を含む挙動を維持している。

## 記録

generate_signalsの各呼び出しで`_entry_filter_audits[symbol]`を更新し、既存の入力記録が有効な場合はfeature_snapshot内の`entry_filter_audit`として保存する。早期return時は過去の証跡を消去。イベント数・並び、追加通信・DB照会は増やさない。記録は診断用で売買許可には使わない。

- matched_rows：その条件に一致した行数。条件間の重複を含む。
- disabled_signals：適用時点でTrueからFalseになったシグナル数。適用順に依存し、条件単独の効果や利益への寄与ではない。
- tail：入力末尾3行の時刻・最終許可・一致条件。未確定足を含む場合があり、新規注文の確定理由とは区別する。
- DBルールは既存処理へ同じ順で委譲し、変更されたシグナルをまとめて記録。各DBルールの詳細な理由付けは今回の対象外。

## 一致検証と注意

変更前5e44d00fのブロックをtests/fixturesへ固定し、境界値とその直前直後、欠損、7銘柄と未知銘柄、LIVE/バックテスト/SIM、空・短いデータを含めて比較する。特徴量等の列も含めた完全一致を検査。

既存のEMA rolling結果のNaN→boolなども互換性のため維持。計算履歴内の除外件数は独立エントリー件数ではない。ソース指紋へentry_filters.pyを追加したため旧シャドー記録と自動的に同一ソースとは扱わない。本番反映・コミットは別途。

2026年11月29日の検証：関連回帰340件、専用107件（重複を除き349件）が成功。7銘柄各384行、計2,688行の保存済み公開足でも変更前の実ソースと全列が完全一致した。これは全リポジトリテストや全期間の約定再生ではない。単回の処理時間測定では診断集計による追加時間は1銘柄あたり最大約0.125秒で、本番の長時間負荷測定は未実施。証跡はoutputs/diagnostics/20261129_entry_filter_*。

## 条件一覧（適用順）

| ID | 無効化対象 | 条件 |
|---|---|---|
| common.long.rsi_cci_required | 'sell_signal' | `~sell_filter` |
| common.long.adx_overheated | 'sell_signal' | `adx >= 50` |
| common.long.multiple_overheated_scores | 'sell_signal' | `overheat_count >= 2` |
| common.short.atr_adx_required | 'buy_signal' | `~buy_filter` |
| common.short.macd_support_required | 'buy_signal' | `macd_short < 0.5` |
| bcc_jpy.short.adx_score_long_lt_0p00435 | 'buy_signal' | `df_5min['adx_score_long'] < 0.00435` |
| bcc_jpy.short.rsi_score_long_between_0p408_0p454 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.408, 0.454)` |
| bcc_jpy.long.cci_score_short_between_0p079_0p136 | 'sell_signal' | `df_5min['cci_score_short'].between(0.079, 0.136)` |
| bcc_jpy.long.cci_score_short_between_0p226_0p254 | 'sell_signal' | `df_5min['cci_score_short'].between(0.226, 0.254)` |
| bcc_jpy.long.cci_score_short_between_0p278_0p337 | 'sell_signal' | `df_5min['cci_score_short'].between(0.278, 0.337)` |
| bcc_jpy.short.bb_score_long_between_0p4_0p48 | 'buy_signal' | `df_5min['bb_score_long'].between(0.4, 0.48)` |
| bcc_jpy.short.mfi_score_long_between_0p1_0p154 | 'buy_signal' | `df_5min['mfi_score_long'].between(0.1, 0.154)` |
| bcc_jpy.short.mfi_score_long_between_0p456_0p536 | 'buy_signal' | `df_5min['mfi_score_long'].between(0.456, 0.536)` |
| bcc_jpy.short.mfi_score_long_between_0p565_0p64 | 'buy_signal' | `df_5min['mfi_score_long'].between(0.565, 0.64)` |
| bcc_jpy.short.mfi_score_long_gt_0p79 | 'buy_signal' | `df_5min['mfi_score_long'] > 0.79` |
| bcc_jpy.long.mfi_score_short_between_0p391_0p431 | 'sell_signal' | `df_5min['mfi_score_short'].between(0.391, 0.431)` |
| bcc_jpy.long.mfi_score_short_between_0p657_0p751 | 'sell_signal' | `df_5min['mfi_score_short'].between(0.657, 0.751)` |
| bcc_jpy.short.rsi_score_long_between_0p475_0p57 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.475, 0.57)` |
| bcc_jpy.long.rsi_score_short_between_0p205_0p237 | 'sell_signal' | `df_5min['rsi_score_short'].between(0.205, 0.237)` |
| bcc_jpy.long.rsi_score_short_between_0p33_0p42 | 'sell_signal' | `df_5min['rsi_score_short'].between(0.33, 0.42)` |
| bcc_jpy.long.rsi_score_short_between_0p556_0p645 | 'sell_signal' | `df_5min['rsi_score_short'].between(0.556, 0.645)` |
| bcc_jpy.short.cci_score_long_between_0p14_0p175 | 'buy_signal' | `df_5min['cci_score_long'].between(0.14, 0.175)` |
| bcc_jpy.long.adx_score_short_lt_0p0594 | 'sell_signal' | `df_5min['adx_score_short'] < 0.0594` |
| bcc_jpy.short.ma_score_long_between_0p0367_0p0546 | 'buy_signal' | `df_5min['ma_score_long'].between(0.0367, 0.0546)` |
| bcc_jpy.short.ma_score_long_between_0p155_0p173 | 'buy_signal' | `df_5min['ma_score_long'].between(0.155, 0.173)` |
| bcc_jpy.short.ma_score_long_between_0p186_0p222 | 'buy_signal' | `df_5min['ma_score_long'].between(0.186, 0.222)` |
| bcc_jpy.long.ma_score_short_between_0p129_0p152 | 'sell_signal' | `df_5min['ma_score_short'].between(0.129, 0.152)` |
| bcc_jpy.short.bb_score_long_gt_0p75 | 'buy_signal' | `df_5min['bb_score_long'] > 0.75` |
| bcc_jpy.long.bb_score_short_gt_0p74 | 'sell_signal' | `df_5min['bb_score_short'] > 0.74` |
| bcc_jpy.short.atr_score_long_between_0p675_0p95 | 'buy_signal' | `df_5min['atr_score_long'].between(0.675, 0.95)` |
| doge_jpy.long.atr_score_short_between_0p0385_0p15 | 'sell_signal' | `df_5min['atr_score_short'].between(0.0385, 0.15)` |
| doge_jpy.short.adx_score_long_between_0p625_0p662 | 'buy_signal' | `df_5min['adx_score_long'].between(0.625, 0.662)` |
| doge_jpy.long.adx_score_short_lt_0p03741 | 'sell_signal' | `df_5min['adx_score_short'] < 0.03741` |
| doge_jpy.long.adx_score_short_between_0p1_0p18 | 'sell_signal' | `df_5min['adx_score_short'].between(0.1, 0.18)` |
| doge_jpy.long.adx_score_short_between_0p228_0p297 | 'sell_signal' | `df_5min['adx_score_short'].between(0.228, 0.297)` |
| doge_jpy.long.adx_score_short_between_0p33_0p382 | 'sell_signal' | `df_5min['adx_score_short'].between(0.33, 0.382)` |
| doge_jpy.long.adx_score_short_between_0p437_0p582 | 'sell_signal' | `df_5min['adx_score_short'].between(0.437, 0.582)` |
| doge_jpy.long.adx_score_short_between_0p822_0p826 | 'sell_signal' | `df_5min['adx_score_short'].between(0.822, 0.826)` |
| doge_jpy.short.ma_score_long_between_0p151_0p165 | 'buy_signal' | `df_5min['ma_score_long'].between(0.151, 0.165)` |
| doge_jpy.long.ma_score_short_between_0p191_0p225 | 'sell_signal' | `df_5min['ma_score_short'].between(0.191, 0.225)` |
| doge_jpy.short.cci_score_long_between_0p553_0p606 | 'buy_signal' | `df_5min['cci_score_long'].between(0.553, 0.606)` |
| doge_jpy.short.cci_score_long_between_0p715_0p845 | 'buy_signal' | `df_5min['cci_score_long'].between(0.715, 0.845)` |
| doge_jpy.long.cci_score_short_gt_0p867 | 'sell_signal' | `df_5min['cci_score_short'] > 0.867` |
| doge_jpy.long.cci_score_short_between_0p315_0p377 | 'sell_signal' | `df_5min['cci_score_short'].between(0.315, 0.377)` |
| doge_jpy.short.adx_score_long_gt_0p997 | 'buy_signal' | `df_5min['adx_score_long'] > 0.997` |
| doge_jpy.short.bb_score_long_between_0p143_0p21 | 'buy_signal' | `df_5min['bb_score_long'].between(0.143, 0.21)` |
| doge_jpy.short.bb_score_long_between_0p35_0p375 | 'buy_signal' | `df_5min['bb_score_long'].between(0.35, 0.375)` |
| doge_jpy.short.bb_score_long_between_0p413_0p444 | 'buy_signal' | `df_5min['bb_score_long'].between(0.413, 0.444)` |
| doge_jpy.short.bb_score_long_between_0p468_0p51 | 'buy_signal' | `df_5min['bb_score_long'].between(0.468, 0.51)` |
| doge_jpy.short.bb_score_long_between_0p565_0p605 | 'buy_signal' | `df_5min['bb_score_long'].between(0.565, 0.605)` |
| doge_jpy.short.rsi_score_long_between_0p13_0p222 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.13, 0.222)` |
| doge_jpy.short.rsi_score_long_between_0p613_0p68 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.613, 0.68)` |
| sol_jpy.short.atr_score_long_between_0p0067_0p0366 | 'buy_signal' | `df_5min['atr_score_long'].between(0.0067, 0.0366)` |
| sol_jpy.long.atr_score_short_between_0p045_0p11 | 'sell_signal' | `df_5min['atr_score_short'].between(0.045, 0.11)` |
| sol_jpy.short.rsi_score_long_between_0p573_0p61 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.573, 0.61)` |
| sol_jpy.short.rsi_score_long_gt_0p757 | 'buy_signal' | `df_5min['rsi_score_long'] > 0.757` |
| sol_jpy.long.rsi_score_short_between_0p12_0p18 | 'sell_signal' | `df_5min['rsi_score_short'].between(0.12, 0.18)` |
| sol_jpy.short.cci_score_long_between_0p114_0p149 | 'buy_signal' | `df_5min['cci_score_long'].between(0.114, 0.149)` |
| sol_jpy.short.cci_score_long_between_0p17_0p264 | 'buy_signal' | `df_5min['cci_score_long'].between(0.17, 0.264)` |
| sol_jpy.short.adx_score_long_between_0p444_0p56 | 'buy_signal' | `df_5min['adx_score_long'].between(0.444, 0.56)` |
| sol_jpy.short.adx_score_long_between_0p2_0p25 | 'buy_signal' | `df_5min['adx_score_long'].between(0.2, 0.25)` |
| sol_jpy.long.adx_score_short_lt_0p15 | 'sell_signal' | `df_5min['adx_score_short'] < 0.15` |
| sol_jpy.long.adx_score_short_gt_0p919 | 'sell_signal' | `df_5min['adx_score_short'] > 0.919` |
| sol_jpy.long.cci_score_short_between_0p3_0p355 | 'sell_signal' | `df_5min['cci_score_short'].between(0.3, 0.355)` |
| sol_jpy.long.cci_score_short_between_0p428_0p496 | 'sell_signal' | `df_5min['cci_score_short'].between(0.428, 0.496)` |
| sol_jpy.short.bb_score_long_between_0p2_0p235 | 'buy_signal' | `df_5min['bb_score_long'].between(0.2, 0.235)` |
| sol_jpy.short.bb_score_long_between_0p425_0p49 | 'buy_signal' | `df_5min['bb_score_long'].between(0.425, 0.49)` |
| sol_jpy.long.bb_score_short_between_0p457_0p552 | 'sell_signal' | `df_5min['bb_score_short'].between(0.457, 0.552)` |
| sol_jpy.long.bb_score_short_gt_0p571 | 'sell_signal' | `df_5min['bb_score_short'] > 0.571` |
| sol_jpy.short.ma_score_long_between_0p2_0p223 | 'buy_signal' | `df_5min['ma_score_long'].between(0.2, 0.223)` |
| sol_jpy.long.ma_score_short_between_0p0566_0p0848 | 'sell_signal' | `df_5min['ma_score_short'].between(0.0566, 0.0848)` |
| ada_jpy.short.atr_score_long_between_0p475_0p59 | 'buy_signal' | `df_5min['atr_score_long'].between(0.475, 0.59)` |
| ada_jpy.long.atr_score_short_between_0p235_0p296 | 'sell_signal' | `df_5min['atr_score_short'].between(0.235, 0.296)` |
| ada_jpy.long.atr_score_short_between_0p38_0p527 | 'sell_signal' | `df_5min['atr_score_short'].between(0.38, 0.527)` |
| ada_jpy.short.adx_score_long_between_0p35_0p63 | 'buy_signal' | `df_5min['adx_score_long'].between(0.35, 0.63)` |
| ada_jpy.short.adx_score_long_between_0p8_0p95 | 'buy_signal' | `df_5min['adx_score_long'].between(0.8, 0.95)` |
| ada_jpy.long.adx_score_short_lt_0p0011 | 'sell_signal' | `df_5min['adx_score_short'] < 0.0011` |
| ada_jpy.long.adx_score_short_between_0p108_0p188 | 'sell_signal' | `df_5min['adx_score_short'].between(0.108, 0.188)` |
| ada_jpy.long.adx_score_short_between_0p51_0p645 | 'sell_signal' | `df_5min['adx_score_short'].between(0.51, 0.645)` |
| ada_jpy.short.rsi_score_long_between_0p105_0p138 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.105, 0.138)` |
| ada_jpy.short.rsi_score_long_between_0p233_0p286 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.233, 0.286)` |
| ada_jpy.short.rsi_score_long_between_0p555_0p617 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.555, 0.617)` |
| ada_jpy.short.rsi_score_long_between_0p691_0p743 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.691, 0.743)` |
| ada_jpy.short.rsi_score_long_gt_0p768 | 'buy_signal' | `df_5min['rsi_score_long'] > 0.768` |
| ada_jpy.long.rsi_score_short_between_0p247_0p372 | 'sell_signal' | `df_5min['rsi_score_short'].between(0.247, 0.372)` |
| ada_jpy.short.bb_score_long_between_0p315_0p37 | 'buy_signal' | `df_5min['bb_score_long'].between(0.315, 0.37)` |
| ada_jpy.long.bb_score_short_gt_0p534 | 'sell_signal' | `df_5min['bb_score_short'] > 0.534` |
| ada_jpy.short.cci_score_long_gt_0p786 | 'buy_signal' | `df_5min['cci_score_long'] > 0.786` |
| ada_jpy.short.cci_score_long_between_0p25_0p296 | 'buy_signal' | `df_5min['cci_score_long'].between(0.25, 0.296)` |
| ada_jpy.short.cci_score_long_between_0p33_0p36 | 'buy_signal' | `df_5min['cci_score_long'].between(0.33, 0.36)` |
| ada_jpy.short.cci_score_long_between_0p493_0p547 | 'buy_signal' | `df_5min['cci_score_long'].between(0.493, 0.547)` |
| ada_jpy.short.cci_score_long_between_0p57_0p616 | 'buy_signal' | `df_5min['cci_score_long'].between(0.57, 0.616)` |
| ada_jpy.long.cci_score_short_between_0p446_0p482 | 'sell_signal' | `df_5min['cci_score_short'].between(0.446, 0.482)` |
| ada_jpy.long.cci_score_short_between_0p6_0p685 | 'sell_signal' | `df_5min['cci_score_short'].between(0.6, 0.685)` |
| ada_jpy.long.cci_score_short_gt_0p786 | 'sell_signal' | `df_5min['cci_score_short'] > 0.786` |
| ada_jpy.short.ma_score_long_between_0p13_0p145 | 'buy_signal' | `df_5min['ma_score_long'].between(0.13, 0.145)` |
| ada_jpy.short.ma_score_long_between_0p173_0p2 | 'buy_signal' | `df_5min['ma_score_long'].between(0.173, 0.2)` |
| ada_jpy.short.ma_score_long_between_0p215_0p33 | 'buy_signal' | `df_5min['ma_score_long'].between(0.215, 0.33)` |
| ada_jpy.long.ma_score_short_between_0p2_0p25 | 'sell_signal' | `df_5min['ma_score_short'].between(0.2, 0.25)` |
| ltc_jpy.short.atr_score_long_between_0p61_0p727 | 'buy_signal' | `df_5min['atr_score_long'].between(0.61, 0.727)` |
| ltc_jpy.short.cci_score_long_between_0p2_0p3 | 'buy_signal' | `df_5min['cci_score_long'].between(0.2, 0.3)` |
| ltc_jpy.short.cci_score_long_between_0p494_0p535 | 'buy_signal' | `df_5min['cci_score_long'].between(0.494, 0.535)` |
| ltc_jpy.short.cci_score_long_between_0p58_0p663 | 'buy_signal' | `df_5min['cci_score_long'].between(0.58, 0.663)` |
| ltc_jpy.short.cci_score_long_between_0p722_0p765 | 'buy_signal' | `df_5min['cci_score_long'].between(0.722, 0.765)` |
| ltc_jpy.long.cci_score_short_between_0p215_0p255 | 'sell_signal' | `df_5min['cci_score_short'].between(0.215, 0.255)` |
| ltc_jpy.long.cci_score_short_lt_0p12 | 'sell_signal' | `df_5min['cci_score_short'] < 0.12` |
| ltc_jpy.long.atr_score_short_between_0p11_0p225 | 'sell_signal' | `df_5min['atr_score_short'].between(0.11, 0.225)` |
| ltc_jpy.long.atr_score_short_between_0p239_0p408 | 'sell_signal' | `df_5min['atr_score_short'].between(0.239, 0.408)` |
| ltc_jpy.short.bb_score_long_between_0p143_0p305 | 'buy_signal' | `df_5min['bb_score_long'].between(0.143, 0.305)` |
| ltc_jpy.short.bb_score_long_between_0p4_0p409 | 'buy_signal' | `df_5min['bb_score_long'].between(0.4, 0.409)` |
| ltc_jpy.short.bb_score_long_between_0p503_0p554 | 'buy_signal' | `df_5min['bb_score_long'].between(0.503, 0.554)` |
| ltc_jpy.short.bb_score_long_gt_0p686 | 'buy_signal' | `df_5min['bb_score_long'] > 0.686` |
| ltc_jpy.long.bb_score_short_between_0p566_0p72 | 'sell_signal' | `df_5min['bb_score_short'].between(0.566, 0.72)` |
| ltc_jpy.short.ma_score_long_between_0p165_0p184 | 'buy_signal' | `df_5min['ma_score_long'].between(0.165, 0.184)` |
| ltc_jpy.long.ma_score_short_between_0p0369_0p0806 | 'sell_signal' | `df_5min['ma_score_short'].between(0.0369, 0.0806)` |
| ltc_jpy.long.ma_score_short_between_0p13_0p162 | 'sell_signal' | `df_5min['ma_score_short'].between(0.13, 0.162)` |
| ltc_jpy.long.ma_score_short_gt_0p25 | 'sell_signal' | `df_5min['ma_score_short'] > 0.25` |
| ltc_jpy.short.adx_score_long_between_0p321_0p395 | 'buy_signal' | `df_5min['adx_score_long'].between(0.321, 0.395)` |
| ltc_jpy.short.adx_score_long_between_0p468_0p562 | 'buy_signal' | `df_5min['adx_score_long'].between(0.468, 0.562)` |
| ltc_jpy.long.adx_score_short_between_0p11_0p145 | 'sell_signal' | `df_5min['adx_score_short'].between(0.11, 0.145)` |
| ltc_jpy.long.adx_score_short_between_0p217_0p305 | 'sell_signal' | `df_5min['adx_score_short'].between(0.217, 0.305)` |
| eth_jpy.long.bb_score_short_between_0p422_0p445 | 'sell_signal' | `df_5min['bb_score_short'].between(0.422, 0.445)` |
| eth_jpy.long.bb_score_short_gt_0p551 | 'sell_signal' | `df_5min['bb_score_short'] > 0.551` |
| eth_jpy.short.mfi_score_long_between_0p27_0p29 | 'buy_signal' | `df_5min['mfi_score_long'].between(0.27, 0.29)` |
| eth_jpy.long.mfi_score_short_between_0p285_0p31 | 'sell_signal' | `df_5min['mfi_score_short'].between(0.285, 0.31)` |
| eth_jpy.short.ma_score_long_between_0p0758_0p09 | 'buy_signal' | `df_5min['ma_score_long'].between(0.0758, 0.09)` |
| eth_jpy.long.ma_score_short_between_0p15_0p17 | 'sell_signal' | `df_5min['ma_score_short'].between(0.15, 0.17)` |
| eth_jpy.short.atr_score_long_between_0p712_0p952 | 'buy_signal' | `df_5min['atr_score_long'].between(0.712, 0.952)` |
| eth_jpy.short.adx_score_long_between_0p4_0p5 | 'buy_signal' | `df_5min['adx_score_long'].between(0.4, 0.5)` |
| eth_jpy.long.mfi_score_short_gt_0p54 | 'sell_signal' | `df_5min['mfi_score_short'] > 0.54` |
| xrp_jpy.short.atr_score_long_between_0p15_0p228 | 'buy_signal' | `df_5min['atr_score_long'].between(0.15, 0.228)` |
| xrp_jpy.long.atr_score_short_between_0p013_0p124 | 'sell_signal' | `df_5min['atr_score_short'].between(0.013, 0.124)` |
| xrp_jpy.long.atr_score_short_between_0p93_0p989 | 'sell_signal' | `df_5min['atr_score_short'].between(0.93, 0.989)` |
| xrp_jpy.short.rsi_score_long_between_0p31_0p42 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.31, 0.42)` |
| xrp_jpy.short.rsi_score_long_between_0p575_0p612 | 'buy_signal' | `df_5min['rsi_score_long'].between(0.575, 0.612)` |
| xrp_jpy.short.rsi_score_long_gt_0p643 | 'buy_signal' | `df_5min['rsi_score_long'] > 0.643` |
| xrp_jpy.long.rsi_score_short_between_0p228_0p5 | 'sell_signal' | `df_5min['rsi_score_short'].between(0.228, 0.5)` |
| xrp_jpy.long.rsi_score_short_between_0p572_0p593 | 'sell_signal' | `df_5min['rsi_score_short'].between(0.572, 0.593)` |
| xrp_jpy.long.rsi_score_short_between_0p702_0p724 | 'sell_signal' | `df_5min['rsi_score_short'].between(0.702, 0.724)` |
| xrp_jpy.short.mfi_score_long_between_0p48_0p54 | 'buy_signal' | `df_5min['mfi_score_long'].between(0.48, 0.54)` |
| xrp_jpy.short.cci_score_long_between_0p0178_0p121 | 'buy_signal' | `df_5min['cci_score_long'].between(0.0178, 0.121)` |
| xrp_jpy.long.cci_score_short_lt_0p084 | 'sell_signal' | `df_5min['cci_score_short'] < 0.084` |
| xrp_jpy.long.cci_score_short_between_0p61_0p69 | 'sell_signal' | `df_5min['cci_score_short'].between(0.61, 0.69)` |
| xrp_jpy.short.adx_score_long_between_0p0348_0p1 | 'buy_signal' | `df_5min['adx_score_long'].between(0.0348, 0.1)` |
| xrp_jpy.short.adx_score_long_between_0p382_0p481 | 'buy_signal' | `df_5min['adx_score_long'].between(0.382, 0.481)` |
| xrp_jpy.short.adx_score_long_between_0p66_0p78 | 'buy_signal' | `df_5min['adx_score_long'].between(0.66, 0.78)` |
| xrp_jpy.long.adx_score_short_lt_0p155 | 'sell_signal' | `df_5min['adx_score_short'] < 0.155` |
| xrp_jpy.long.adx_score_short_between_0p221_0p306 | 'sell_signal' | `df_5min['adx_score_short'].between(0.221, 0.306)` |
| xrp_jpy.long.adx_score_short_between_0p7_0p763 | 'sell_signal' | `df_5min['adx_score_short'].between(0.7, 0.763)` |
| xrp_jpy.short.ma_score_long_between_0p175_0p22 | 'buy_signal' | `df_5min['ma_score_long'].between(0.175, 0.22)` |
| xrp_jpy.short.ma_score_long_gt_0p293 | 'buy_signal' | `df_5min['ma_score_long'] > 0.293` |
| xrp_jpy.short.bb_score_long_between_0p251_0p278 | 'buy_signal' | `df_5min['bb_score_long'].between(0.251, 0.278)` |
| xrp_jpy.short.bb_score_long_between_0p478_0p573 | 'buy_signal' | `df_5min['bb_score_long'].between(0.478, 0.573)` |
| xrp_jpy.short.bb_score_long_between_0p67_0p896 | 'buy_signal' | `df_5min['bb_score_long'].between(0.67, 0.896)` |
| xrp_jpy.long.bb_score_short_gt_0p78 | 'sell_signal' | `df_5min['bb_score_short'] > 0.78` |
| final.long.macd_middle_band | 'sell_signal' | `blocked_long` |
| final.long.macd_adx_overheated | 'sell_signal' | `overheated_long` |
| final.short.previous_prices_below_ema | 'buy_signal' | `buy_mask` |
| final.long.previous_prices_above_ema | 'sell_signal' | `sell_mask` |
| final.both.macd_not_ready | ['buy_signal', 'sell_signal'] | `~macd_scores['macd_score_ready']` |
