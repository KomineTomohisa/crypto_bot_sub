from datetime import datetime,timedelta,timezone
from types import SimpleNamespace
import logging
import uuid

import pytest
from notification_outbox import DeliveryDeferred,line_retry_failure
from test_notification_outbox import queued,worker,jobs
from test_exchange_maintenance import availability,OPEN,pause
from test_bot_execution_integration import BOT,method


@pytest.mark.parametrize('message,reason,seconds',[
 ('You have reached your monthly limit.','LineMessageQuotaExceeded',3600),
 ('The API rate limit has been exceeded. Try again later.','LineRateLimited',60),
 ('unexpected secret server text','LineRateLimited',60),
])
def test_safe_line_failure_classification(message,reason,seconds):
 failure=line_retry_failure(SimpleNamespace(status_code=429,json=lambda:{'message':message}))
 assert (failure.reason,failure.retry_seconds)==(reason,seconds)
 assert message not in str(failure)


def test_actual_sender_propagates_quota_without_swallowing_it(monkeypatch):
 fn,ns=method(BOT,'_send_line');closed=[]
 monkeypatch.setenv('LINE_CHANNEL_ACCESS_TOKEN','fixture-token')
 ns['requests']=SimpleNamespace(post=lambda *a,**kw:SimpleNamespace(status_code=429,json=lambda:{'message':'You have reached your monthly limit.'},close=lambda:closed.append(1)))
 with pytest.raises(DeliveryDeferred,match='LineMessageQuotaExceeded'):
  fn(SimpleNamespace(logger=logging.getLogger('test')),'subject','body',retry_key=str(uuid.uuid4()),recipient='fixture-user')
 assert closed==[1]


def test_channel_backoff_survives_restart_and_allows_email(store):
 queued(store,channels=('line',),key='first')
 def limited(*args):raise DeliveryDeferred('LineMessageQuotaExceeded',3600)
 w=worker(store,limited)
 try:assert w.process_one()
 finally:w.close()
 row=jobs(store)[0]
 assert row['last_error_type']=='LineMessageQuotaExceeded' and row['delivered_at'] is None
 assert row['next_attempt_at']-row['first_attempt_at']>=timedelta(minutes=59)
 queued(store,channels=('line',),key='new-during-pause')
 assert store.claim_notification('test') is None
 queued(store,channels=('email',),key='email-during-pause')
 mail=store.claim_notification('test');assert mail['channel']=='email'
 store.finish_notification('test',mail,True)
 assert store.claim_notification('test',now=row['next_attempt_at']+timedelta(seconds=1)) is not None


def test_stale_claim_cannot_defer_other_jobs(store):
 queued(store,channels=('line',),key='first');old=store.claim_notification('test')
 at=datetime.now(timezone.utc)+timedelta(seconds=601)
 newer=store.claim_notification('test',now=at)
 assert newer['claim_token']!=old['claim_token']
 assert not store.finish_notification('test',old,False,channel_retry_seconds=3600)
 queued(store,channels=('line',),key='not-blocked')
 assert store.claim_notification('test') is not None


def test_invalid_status_short_retry_backoff_and_recovery(caplog):
 caplog.set_level(logging.INFO)
 gate,clock=availability()
 assert not gate.poll(lambda:{'status':0,'data':'secret-must-not-leak'})
 assert gate.seconds_until_probe()==5 and not gate.entries_allowed
 assert 'data_not_object' in caplog.text and 'secret-must-not-leak' not in caplog.text
 for delay in (10,20,30):
  clock.advance(gate.seconds_until_probe())
  assert not gate.poll(lambda:None)
  assert gate.seconds_until_probe()==delay
 clock.advance(30);assert gate.poll(lambda:OPEN)
 assert gate.seconds_until_probe()==30 and 'after probe failure' in caplog.text


def test_failed_maintenance_probe_preserves_pause_interval():
 gate,clock=availability();pause(gate);clock.advance(60)
 assert not gate.poll(lambda:None)
 assert gate.blocked and gate.seconds_until_probe()==60
