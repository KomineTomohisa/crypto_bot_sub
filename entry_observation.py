"""Observations only: no entry permission, thresholds, network or order calls."""
from datetime import timedelta
from trading_execution import ExecutionError,decimal,timestamp


def observe_entry(bar, decision_price, side, quote, observed_at):
    at=timestamp(observed_at)
    result={'version':'entry_freshness_observation_v1','mode':'observe_only',
            'observed_at':at.isoformat(),'status':'unavailable'}
    try:
        if side not in ('BUY','SELL'):raise ValueError('Invalid side')
        close_at=timestamp(bar)+timedelta(minutes=15)
        age=(at-close_at).total_seconds()
        if age<0:raise ValueError('Unclosed decision bar')
        result.update(decision_age_seconds=age,decision_closed_at=close_at.isoformat())
        reference=decimal(decision_price,positive=True)
        if not isinstance(quote,dict):raise ValueError('Missing quote')
        quote_age=(at-timestamp(quote.get('quoted_at'))).total_seconds()
        if quote_age<0:raise ValueError('Future quote')
        result.update(quote_age_seconds=quote_age,quote_fresh=quote_age<=90)
        key='ask' if side=='BUY' else 'bid'
        price=decimal(quote.get(key),positive=True)
        bid=decimal(quote.get('bid'),positive=True);ask=decimal(quote.get('ask'),positive=True)
        if bid>ask:raise ValueError('Crossed quote')
        pct=(price/reference-1)*100
        result.update(status='observed',price_source=key,decision_price=str(reference),
            reference_price=str(price),bid=str(bid),ask=str(ask),quoted_at=timestamp(quote['quoted_at']).isoformat(),
            price_change_pct=float(pct),adverse_change_pct=float(pct if side=='BUY' else -pct))
    except (ExecutionError,ValueError,TypeError,KeyError,ArithmeticError):
        pass
    return result
