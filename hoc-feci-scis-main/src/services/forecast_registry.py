import hashlib,json,uuid
from datetime import datetime,timezone
import pandas as pd


def signature(*items):
    h=hashlib.sha256()
    for item in items:
        if isinstance(item,pd.DataFrame):
            h.update(str(list(item.columns)).encode()); h.update(pd.util.hash_pandas_object(item,index=True).values.tobytes())
        else: h.update(json.dumps(item,sort_keys=True,default=str).encode())
    return h.hexdigest()


def metadata(hist,config,engine):
    return dict(run_id=str(uuid.uuid4()),created_at=datetime.now(timezone.utc).isoformat(),forecast_origin=str(hist.date.max()),engine=engine,data_hash=signature(hist),configuration_hash=signature(config),validation_status='Experimental')
