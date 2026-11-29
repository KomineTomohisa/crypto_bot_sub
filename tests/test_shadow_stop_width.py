from copy import deepcopy
import pandas as pd
import pytest

from strategy_policy import BASELINE, CANDIDATE, policy
from strategy_shadow import METHODS, STOP90_SHADOW, ShadowComparison
from strategy_recording import digest
from test_bot_execution_integration import BOT, method
from test_strategy_shadow import SYMBOL, AT, COSTS, features, observe, core


def test_new_book_preserves_baseline_entry_and_profit_protection():
    c=core();observe(c)
    assert set(c.books)=={BASELINE.version,CANDIDATE.version,STOP90_SHADOW}
    baseline=c.books[BASELINE.version];candidate=c.books[STOP90_SHADOW]
    assert baseline['account'].positions==candidate['account'].positions
    assert candidate['strategy'].strategy_policy==BASELINE
    assert candidate['stop_loss_multiplier']==.9
    assert baseline['stop_loss_multiplier']==1.
    assert c.identity['schema']=='strategy_shadow_v2'
    with pytest.raises(ValueError):policy(STOP90_SHADOW)  # Cannot select it as a live policy.
    observe(c,AT+pd.Timedelta(seconds=30),99)
    assert baseline['strategy'].short_profit_lock_armed[SYMBOL]
    assert candidate['strategy'].short_profit_lock_armed[SYMBOL]


@pytest.mark.parametrize('side', ['long','short'])
def test_real_dynamic_levels_keep_tp_and_only_scale_stop_distance(side):
    c=core();zones={digest(q):[] for q in c.sr_queries(SYMBOL)}
    states=[c.books[n]['strategy'] for n in (BASELINE.version,STOP90_SHADOW)]
    for s in states:s.at=AT;s.zones=deepcopy(zones)
    a,b=[s.calculate_dynamic_exit_levels(SYMBOL,features(),side,100.) for s in states]
    assert b['take_profit_price']==a['take_profit_price']
    assert b['stop_loss_price']==pytest.approx(100+(a['stop_loss_price']-100)*.9)
    assert b['stop_loss_ratio']==pytest.approx(b['stop_loss_price']/100)


def fixed_levels(self,symbol,history,side,entry):
    return {'take_profit_price':entry+(5 if side=='long' else -5),
            'stop_loss_price':entry+(-2 if side=='long' else 2)}


@pytest.mark.parametrize('side,price',[('short',101.9),('long',98.1)])
def test_new_stop_closes_only_virtual_candidate_and_restores_identically(tmp_path,side,price):
    from strategy_shadow import ShadowFile
    methods={n:method(BOT,n)[0] for n in METHODS};methods['calculate_dynamic_exit_levels']=fixed_levels
    def create():return ShadowComparison('fixture',[SYMBOL],10000,1000,COSTS,methods,fingerprint='test')
    c=create();frame=features();frame['buy_signal']=side=='short';frame['sell_signal']=side=='long'
    observe(c,frame=frame)
    observe(c,AT+pd.Timedelta(seconds=30),price,frame=frame)
    assert len(c.books[STOP90_SHADOW]['trades'])==1
    assert not c.books[BASELINE.version]['trades']
    assert not c.books[CANDIDATE.version]['trades']
    assert c.report()['books'][STOP90_SHADOW]['max_observation_drawdown']>0
    file=ShadowFile(tmp_path)
    try:
        file.save(c);other=create();other.restore(file.load())
        assert digest(other.snapshot())==digest(c.snapshot())
        at=AT+pd.Timedelta(seconds=60)
        observe(c,at,100,frame=features(at));observe(other,at,100,frame=features(at))
        assert digest(other.snapshot())==digest(c.snapshot())
    finally:file.close()


def test_changing_experiment_identity_refuses_old_state():
    c=core();saved=c.snapshot();saved['identity']['shadow_cases'][-1]['stop_loss_multiplier']=.8
    with pytest.raises(ValueError,match='changed'):c.restore(saved)


def test_all_books_remain_without_order_gateway():
    for book in core().books.values():
        state=book['strategy']
        assert not any(hasattr(state,n) for n in ('gmo_api','_execution','execute_order'))
