from datetime import datetime,timedelta,timezone
import pytest
from entry_observation import observe_entry

AT=datetime(2026,11,28,7,12,tzinfo=timezone.utc)
BAR=AT.replace(minute=45,hour=6)

def quote(**kw):return dict(bid='98',ask='102',quoted_at=AT.isoformat(),**kw)

@pytest.mark.parametrize('side,key,pct',[('BUY','ask',2.),('SELL','bid',2.)])
def test_side_specific_price_and_age(side,key,pct):
    r=observe_entry(BAR,100,side,quote(),AT)
    assert r['status']=='observed' and r['mode']=='observe_only'
    assert r['decision_age_seconds']==720 and r['price_source']==key and r['adverse_change_pct']==pct

@pytest.mark.parametrize('bad',[None,{}, {'bid':True,'ask':'102','quoted_at':AT.isoformat()}, {'bid':'103','ask':'102','quoted_at':AT.isoformat()}])
def test_invalid_quotes_are_missing_observations_not_entry_decisions(bad):
    r=observe_entry(BAR,100,'BUY',bad,AT)
    assert r['status']=='unavailable' and r['decision_age_seconds']==720

def test_stale_quote_is_labeled_without_permission_decision():
    q=quote();q['quoted_at']=(AT-timedelta(seconds=91)).isoformat()
    r=observe_entry(BAR,100,'SELL',q,AT)
    assert r['status']=='observed' and not r['quote_fresh']
    assert 'allowed' not in r and 'blocked' not in r

def test_future_quote_and_unclosed_bar_are_not_valid():
    q=quote();q['quoted_at']=(AT+timedelta(seconds=1)).isoformat()
    assert observe_entry(BAR,100,'SELL',q,AT)['status']=='unavailable'
    assert observe_entry(AT,100,'SELL',quote(),AT)['status']=='unavailable'

def test_input_quote_is_not_mutated():
    q=quote();before=dict(q);observe_entry(BAR,100,'SELL',q,AT);assert q==before


def test_existing_ticker_getter_retains_bid_ask_without_extra_request():
    from test_exit_quote_validation import price_reader,ticker,AT as QUOTE_AT
    bot,read,calls,closed,events=price_reader([ticker('100')])
    assert read()==100 and len(calls)==1
    assert bot._latest_market_quotes['ltc_jpy']==dict(
        bid='99',ask='101',last='100',quoted_at=QUOTE_AT.isoformat())
