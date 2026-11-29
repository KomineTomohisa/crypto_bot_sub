from copy import deepcopy
from decimal import Decimal
import uuid
import pytest

from trading_execution import ExecutionError,ExecutionService
from test_execution import service,records
from test_execution_recovery import bot_for


def closed_position(store):
    svc,api=service(store)
    svc.submit('LTC_JPY','BUY',10)
    bot=bot_for(svc);bot._sync_live_positions()
    original=deepcopy(api.position_rows[0])
    bot._close_live_position('ltc_jpy','original-stop',None,None)
    assert not api.position_rows and not store.pending('test')
    return svc,api,original


def stale_request(store,original,*,ids=None,size='10'):
    pid=str(original['positionId'])
    batch=dict(id=uuid.uuid4().hex,symbol='ltc_jpy',side='long',reason='stale-stop',positions=None,
               target_ids=[pid] if ids is None else ids,target_sizes={pid:size} if ids is None else None,
               target_total=size,scores={},user_id=None,feature_snapshot=None)
    return store.save_close_batch('test','LTC_JPY',batch)


def test_restart_retires_stale_request_only_from_proven_closed_fills(store):
    svc,api,original=closed_position(store);stale_request(store,original)
    before=(len(api.posts),len(records(store,'bot_execution_fills')),len(records(store,'trades')))
    restarted=bot_for(ExecutionService(svc.gateway,store,'test'))
    restarted._recover_live_orders();restarted._recover_live_orders()
    assert not store.close_batches('test') and not store.pending('test')
    assert before==(len(api.posts),len(records(store,'bot_execution_fills')),len(records(store,'trades')))
    assert records(store,'bot_close_batches')[-1]['completed']
    assert any(r['payload'].get('completion_evidence') for r in records(store,'bot_close_batches'))


def test_replacement_position_is_never_closed_by_obsolete_request(store):
    svc,api,original=closed_position(store);stale_request(store,original)
    api.position_rows=[{**original,'positionId':'999'}];posts=len(api.posts)
    bot_for(svc)._recover_live_orders()
    assert len(api.posts)==posts and api.position_rows[0]['positionId']=='999'
    assert not store.close_batches('test')


@pytest.mark.parametrize('change',['empty_ids','unknown_id','wrong_side','too_large','still_present'])
def test_incomplete_or_inconsistent_evidence_cannot_complete(store,change):
    svc,api,original=closed_position(store)
    if change=='empty_ids':batch=stale_request(store,original,ids=[])
    elif change=='unknown_id':batch=stale_request(store,original,ids=['999'])
    else:batch=stale_request(store,original,size='11' if change=='too_large' else '10')
    if change=='wrong_side':
        from sqlalchemy import text
        with store.engine.begin() as c:c.execute(text("UPDATE bot_close_batches SET payload=jsonb_set(payload,'{side}','\"short\"') WHERE batch_id=:id"),{'id':batch['id']})
    positions=[original] if change=='still_present' else []
    assert not store.finish_reconciled_close_request('test','LTC_JPY',batch['id'],positions)
    assert store.close_batches('test')


def test_disappearance_after_partial_fill_is_not_completion(store):
    svc,api=service(store);svc.submit('LTC_JPY','BUY',10);original=deepcopy(api.position_rows[0])
    api.fill_ratio=Decimal('.5')
    svc.submit('LTC_JPY','SELL',10,position_id=original['positionId'],context={'baseline':original,'bot_symbol':'ltc_jpy'})
    batch=stale_request(store,original,size='5');api.position_rows=[];posts=len(api.posts)
    assert not store.finish_reconciled_close_request('test','LTC_JPY',batch['id'],[])
    with pytest.raises(ExecutionError,match='without verified completion'):
        bot_for(svc)._drive_live_close_batch(batch)
    assert len(api.posts)==posts and store.close_batches('test')


def test_other_account_cannot_retire_request(store):
    _,_,original=closed_position(store);batch=stale_request(store,original)
    assert not store.finish_reconciled_close_request('other-account','LTC_JPY',batch['id'],[])
    assert store.close_batches('test')


def test_unfinalized_related_order_blocks_completion(store):
    from sqlalchemy import text
    _,_,original=closed_position(store);batch=stale_request(store,original)
    with store.engine.begin() as c:c.execute(text("UPDATE bot_order_intents SET finalized=false WHERE settle_type='CLOSE'"))
    assert not store.finish_reconciled_close_request('test','LTC_JPY',batch['id'],[])
    assert store.close_batches('test')


def test_completion_and_evidence_rollback_together_on_database_failure(store):
    from sqlalchemy import event
    _,_,original=closed_position(store);batch=stale_request(store,original)
    def fail(conn,cursor,statement,params,context,many):
        if 'UPDATE bot_order_intents SET context=context' in statement:raise RuntimeError('test failure')
    event.listen(store.engine,'before_cursor_execute',fail)
    try:
        with pytest.raises(RuntimeError,match='test failure'):
            store.finish_reconciled_close_request('test','LTC_JPY',batch['id'],[])
    finally:event.remove(store.engine,'before_cursor_execute',fail)
    assert any(b['id']==batch['id'] for b in store.close_batches('test'))
    assert not next(r for r in records(store,'bot_close_batches') if r['batch_id']==batch['id'])['completed']


def test_concurrent_completion_is_idempotent(store):
    from concurrent.futures import ThreadPoolExecutor
    _,_,original=closed_position(store);batch=stale_request(store,original)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(lambda _:store.finish_reconciled_close_request('test','LTC_JPY',batch['id'],[]),range(2)))
    assert sorted(results)==[False,True]
    assert not store.close_batches('test')
