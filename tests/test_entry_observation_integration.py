from datetime import datetime,timezone,timedelta
import pytest
from test_execution import service,FakeBot,records


@pytest.mark.parametrize('failure',[False,True])
def test_observation_persisted_before_post_without_changing_order(store,monkeypatch,failure):
    svc,api=service(store);bot=FakeBot(svc)
    now=datetime.now(timezone.utc)
    bot._latest_market_quotes={'ltc_jpy':{'bid':'99','ask':'101','quoted_at':now.isoformat()}}
    if failure:
        def fail(*a):raise RuntimeError('sensitive observation failure')
        monkeypatch.setattr('entry_observation.observe_entry',fail)
    result=bot._execute_live_entry('ltc_jpy','buy',10,signal_raw={
        'decision_bar':str(now-timedelta(minutes=20)),'decision_price':'100'})
    assert result['finalized'] and len(api.posts)==1
    ctx=records(store,'bot_order_intents')[0]['context']['entry_observation']
    assert ctx['mode']=='observe_only'
    assert ctx['status']==('unavailable' if failure else 'observed')
    if not failure:assert ctx['price_source']=='ask' and ctx['decision_age_seconds']>=300
    assert 'sensitive' not in str(ctx)
