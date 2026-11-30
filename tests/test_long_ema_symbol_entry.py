from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
import entry_filters
from entry_filters import add_long_entry_candidates, apply_entry_exclusions
from strategy_decisions import entry_side
from strategy_policy import BASELINE, LONG_EMA_NO_SYMBOL, policy, position_policy
from test_entry_filter_refactor import frame
from test_bot_execution_integration import BOT, method

AT=pd.Timestamp('2026-11-30T12:00:00+09:00')

def pair(**updates):
    latest=pd.Series(dict(timestamp=AT-pd.Timedelta(minutes=15),buy_signal=False,sell_signal=False,
                          entry_long_signal=True,entry_long_ema25_rising=True))
    previous=latest.copy();previous['timestamp']=AT-pd.Timedelta(minutes=30)
    for key,value in updates.items():latest[key]=value
    return latest,previous

def test_new_policy_admits_only_new_columns_and_retains_short_priority():
    rows=pair()
    assert entry_side(*rows,AT,policy=BASELINE) is None
    assert entry_side(*rows,AT,policy=LONG_EMA_NO_SYMBOL)=='long'
    rows[0]['buy_signal']=rows[1]['buy_signal']=True
    rows[0]['entry_long_ema25_rising']=False
    assert entry_side(*rows,AT,policy=LONG_EMA_NO_SYMBOL)=='short'

@pytest.mark.parametrize('field,value',[('entry_long_signal',False),('entry_long_signal',np.nan),
    ('entry_long_ema25_rising',False),('entry_long_ema25_rising',np.nan)])
def test_new_policy_fails_closed(field,value):
    rows=pair(**{field:value})
    assert entry_side(*rows,AT,policy=LONG_EMA_NO_SYMBOL) is None
    rows[0].drop(labels=[field],inplace=True)
    assert entry_side(*rows,AT,policy=LONG_EMA_NO_SYMBOL) is None

def test_cooldown_and_closed_bar_requirements_survive():
    rows=pair()
    assert entry_side(*rows,AT,AT+pd.Timedelta(minutes=1),policy=LONG_EMA_NO_SYMBOL) is None
    rows[1]['timestamp']-=pd.Timedelta(minutes=15)
    assert entry_side(*rows,AT,policy=LONG_EMA_NO_SYMBOL) is None

def test_policy_roundtrip_and_old_position_settings_are_preserved():
    assert policy(LONG_EMA_NO_SYMBOL.version)==policy(LONG_EMA_NO_SYMBOL.snapshot())==LONG_EMA_NO_SYMBOL
    assert {k:v for k,v in LONG_EMA_NO_SYMBOL.snapshot().items() if k!='version'}=={k:v for k,v in BASELINE.snapshot().items() if k!='version'}
    bot=SimpleNamespace(strategy_policy=LONG_EMA_NO_SYMBOL,position_policies={'x':BASELINE.snapshot()})
    assert position_policy(bot,'x')==BASELINE

@pytest.mark.parametrize('symbol',['doge_jpy','sol_jpy','ada_jpy','ltc_jpy','bcc_jpy','eth_jpy','xrp_jpy'])
def test_candidate_preserves_legacy_signals_and_is_causal(symbol):
    data=frame();data['timestamp']=pd.date_range(end=AT,periods=len(data),freq='15min')
    data['sell_score_scaled']=1.;data['macd_score_ready']=True
    apply_entry_exclusions(data,symbol,static_rules=True,macd_ready=data.macd_score_ready)
    legacy=data[['buy_signal','sell_signal']].copy()
    prefix=data.iloc[:300].copy()
    add_long_entry_candidates(data,symbol,static_rules=True,sell_threshold=0)
    add_long_entry_candidates(prefix,symbol,static_rules=True,sell_threshold=0)
    pd.testing.assert_frame_equal(data[['buy_signal','sell_signal']],legacy)
    pd.testing.assert_frame_equal(data.iloc[:300][['entry_long_signal','entry_long_ema25_rising']],prefix[['entry_long_signal','entry_long_ema25_rising']])

def test_skip_removes_symbol_long_masks_only(monkeypatch):
    def common(df,disable,symbol):disable('common.long.test',pd.Series(df.index==1,index=df.index),'sell_signal')
    def symbol(df,disable):
        disable('test.long.test',pd.Series(df.index==2,index=df.index),'sell_signal')
        disable('test.short.test',pd.Series(df.index==3,index=df.index),'buy_signal')
    def final(df,disable,ready):disable('final.both.macd_not_ready',~ready['macd_score_ready'],['buy_signal','sell_signal'])
    monkeypatch.setattr(entry_filters,'apply_common_exclusions',common)
    monkeypatch.setattr(entry_filters,'apply_final_exclusions',final)
    monkeypatch.setitem(entry_filters.SYMBOL_EXCLUSIONS,'test',symbol)
    df=pd.DataFrame(dict(buy_signal=[True]*5,sell_signal=[True]*5));ready=pd.Series([False,True,True,True,True])
    apply_entry_exclusions(df,'test',static_rules=True,macd_ready=ready,skip_symbol_longs=True)
    assert df.sell_signal.tolist()==[False,False,True,True,True]
    assert df.buy_signal.tolist()==[False,True,True,False,True]

@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf,0.,-1.,100.])
def test_slope_requires_finite_positive_strict_rise(bad):
    df=frame().iloc[:6].copy();df['timestamp']=pd.date_range(end=AT,periods=6,freq='15min')
    df['EMA_long']=100.;df.iloc[-1,df.columns.get_loc('EMA_long')]=bad
    df['sell_score_scaled']=1.;df['macd_score_ready']=True
    add_long_entry_candidates(df,'doge_jpy',static_rules=True,sell_threshold=0)
    assert not df.entry_long_ema25_rising.iloc[-1]

def test_slope_gap_and_missing_history_block():
    df=frame().iloc[:6].copy();df['timestamp']=pd.date_range(end=AT,periods=6,freq='15min');df['EMA_long']=np.arange(100.,106.)
    df['sell_score_scaled']=1.;df['macd_score_ready']=True
    add_long_entry_candidates(df,'doge_jpy',static_rules=True,sell_threshold=0)
    assert df.entry_long_ema25_rising.tolist()==[False,False,False,False,True,True]
    df.iloc[-2,df.columns.get_loc('timestamp')]-=pd.Timedelta(minutes=15)
    add_long_entry_candidates(df,'doge_jpy',static_rules=True,sell_threshold=0)
    assert not df.entry_long_ema25_rising.iloc[-1]

def test_live_method_uses_the_shared_new_policy():
    fn,_=method(BOT,'_entry_direction')
    bot=SimpleNamespace(strategy_policy=LONG_EMA_NO_SYMBOL,reentry_block_until={},_record_inputs=False)
    assert fn(bot,'ltc_jpy',*pair(),AT)=='long'
    assert bot._entry_notification_context['ltc_jpy']['strategy_policy']==LONG_EMA_NO_SYMBOL.snapshot()


def test_receipt_explains_actual_admission_instead_of_legacy_exit_flag():
    from trade_notifications import compose_execution_notice,entry_snapshot
    from test_trade_notifications import receipt
    result=receipt('OPEN','BUY');context=result['intent']['context']
    context['strategy_policy']=LONG_EMA_NO_SYMBOL.snapshot()
    snapshot=entry_snapshot(pair()[0],{})
    context['notification']['signals']=snapshot['signals']
    _,body,_=compose_execution_notice(result)
    assert '確定足のロングシグナル: 成立' in body
    assert 'EMA25が1時間前より上向き: 成立' in body
    assert '銘柄別の除外を省略' in body
    assert '確定足2本で同方向のシグナルが連続' in body


def test_receipt_missing_new_admission_never_claims_legacy_signal_as_new():
    from trade_notifications import compose_execution_notice
    from test_trade_notifications import receipt
    result=receipt('OPEN','BUY');result['intent']['context']['strategy_policy']=LONG_EMA_NO_SYMBOL.snapshot()
    _,body,_=compose_execution_notice(result)
    assert '確定足のロングシグナル: 記録なし' in body
    assert '確定足2本で同方向のシグナルが連続' not in body
