import importlib.util
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from entry_filters import RULE_INVENTORY, apply_entry_exclusions

spec = importlib.util.spec_from_file_location('original_entry_filters', Path(__file__).parent/'fixtures/entry_filters_5e44d00f.py')
oracle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(oracle)


def frame():
    rng = np.random.default_rng(981)
    columns = {key for rule in RULE_INVENTORY for key in re.findall(r"df_5min\['([^']+)'\]", rule['condition'])}
    columns |= {'RSI', 'CCI', 'ADX', 'close', 'EMA_long', 'bb_score_short', 'rsi_score_short', 'cci_score_short', 'atr_score_short', 'macd_score_short', 'macd_score_long', 'adx_score_long'}
    data = {c: rng.uniform(-.2, 1.2, 600) for c in columns}
    data.update(RSI=rng.uniform(0, 100, 600), CCI=rng.uniform(-150, 150, 600), ADX=rng.uniform(0, 100, 600), close=rng.uniform(90, 110, 600), EMA_long=np.full(600, 100.))
    result = pd.DataFrame(data, index=np.arange(600)*3+17)
    # Include exact numeric boundaries and adjacent floating-point values.
    for c in columns:
        bounds = []
        for rule in RULE_INVENTORY:
            if f"['{c}']" in rule['condition']:
                bounds.extend(float(n) for n in re.findall(r'(?<![a-zA-Z_])\d+\.\d+|(?<![a-zA-Z_])\b\d+\b', rule['condition']))
        values = [v for b in bounds for v in (np.nextafter(b, -np.inf), b, np.nextafter(b, np.inf))]
        if values:result.iloc[:len(values), result.columns.get_loc(c)] = values
    result.iloc[4:8] = np.nan
    result['buy_signal'] = rng.choice([True, False], 600)
    result['sell_signal'] = rng.choice([True, False], 600)
    return result


@pytest.mark.parametrize('symbol', ['bcc_jpy','doge_jpy','sol_jpy','ada_jpy','ltc_jpy','eth_jpy','xrp_jpy','unknown'])
@pytest.mark.parametrize('mode', ['live', 'backtest', 'sim'])
@pytest.mark.parametrize('length', [0,1,2,600])
def test_exact_frame_parity(symbol, mode, length):
    before=frame().iloc[:length].copy();expected=before.copy();actual=before.copy()
    ready=pd.Series(np.arange(length)%3!=0,index=before.index)
    def sim_rules(df, *args, **kwargs):
        df.loc[df['ADX']>40, 'buy_signal']=False
    bot=SimpleNamespace(exchange_settings_gmo={'live_trade':mode=='live'}, is_backtest=mode=='backtest', _apply_rule_thresholds=sim_rules)
    oracle.original_filters(bot,symbol,expected,{'macd_score_ready':ready})
    audit=apply_entry_exclusions(actual,symbol,static_rules=mode!='sim',macd_ready=ready,sim_rules=sim_rules)
    pd.testing.assert_frame_equal(actual,expected,check_exact=True)
    assert not (actual[['buy_signal','sell_signal']] & ~before[['buy_signal','sell_signal']]).any().any()
    assert sum(r['disabled_signals'] for r in audit['rules'])==int((before[['buy_signal','sell_signal']] & ~actual[['buy_signal','sell_signal']]).sum().sum())
    assert len(audit['tail'])==min(3,length)
    import json
    json.dumps(audit,allow_nan=False)


def test_inventory_ids_are_unique():
    assert len(RULE_INVENTORY)==160
    assert len({r['id'] for r in RULE_INVENTORY})==160


def test_sim_callback_retains_position_in_rule_order():
    df=frame().iloc[:10].copy();seen=[]
    def callback(frame):seen.append(frame.copy())
    apply_entry_exclusions(df,'eth_jpy',static_rules=False,macd_ready=pd.Series(True,index=df.index),sim_rules=callback)
    assert len(seen)==1


@pytest.mark.parametrize('missing', ['RSI','CCI','ADX','macd_score_short','macd_score_long','EMA_long','atr_score_short'])
def test_missing_optional_columns_keep_original_behavior(missing):
    actual=frame().drop(columns=missing);expected=actual.copy()
    ready=pd.Series(True,index=actual.index)
    bot=SimpleNamespace(exchange_settings_gmo={'live_trade':True},is_backtest=False)
    oracle.original_filters(bot,'unknown',expected,{'macd_score_ready':ready})
    apply_entry_exclusions(actual,'unknown',static_rules=True,macd_ready=ready)
    pd.testing.assert_frame_equal(actual,expected,check_exact=True)


def test_filter_evidence_is_stored_in_existing_snapshot(tmp_path):
    from test_observation_recording import capture_session
    from strategy_recording import read_journal
    events=read_journal(capture_session(tmp_path))
    assert events[1]['kind']=='feature_snapshot'
    audit=events[1]['payload']['entry_filter_audit']
    assert audit['symbol']=='doge_jpy'
    assert len(audit['tail'])==3 and audit['rules']
    assert all(e['kind']!='entry_filter_audit' for e in events)


def test_empty_input_does_not_reuse_previous_filter_evidence():
    from replay_observations import offline_signal_bot
    bot=offline_signal_bot({'live_trade':True,'is_backtest':False})
    bot._entry_filter_audits={'doge_jpy':{'stale':True}}
    result=bot.generate_signals('doge_jpy',pd.DataFrame(),pd.DataFrame())
    assert result.empty
    assert 'doge_jpy' not in bot._entry_filter_audits
