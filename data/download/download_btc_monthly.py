"""Downloads the monthly Binance candles again and rebuilds the datasets with the original preparation script."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import importlib.util,sys,zipfile,io,time,hashlib,csv
import pandas as pd,requests
sys.path.insert(0,str(next(p for p in Path(__file__).resolve().parents if (p / "common" / "paths.py").is_file()) / "common"))
from paths import DATA_BTC, DATA_RAW
B=DATA_RAW;MET=B/'cache_metrics';MET.mkdir(parents=True,exist_ok=True);K=B/'cache_klines_monthly';K.mkdir(parents=True,exist_ok=True);A=B/'cache_api';A.mkdir(parents=True,exist_ok=True)
spec=importlib.util.spec_from_file_location('prepare_btc',Path(__file__).resolve().parent/'prepare_btc_data.py');M=importlib.util.module_from_spec(spec);sys.modules[spec.name]=M;spec.loader.exec_module(M)
orig=requests.get
def safe_get(url,**kw):
 if 'fapi.binance.com' not in url:return orig(url,**kw)
 key=hashlib.sha256((url+'|'+repr(sorted((kw.get('params') or {}).items()))).encode()).hexdigest();p=A/(key+'.json')
 if p.exists():
  r=requests.Response();r.status_code=200;r._content=p.read_bytes();r.url=url;return r
 err=None
 for n in range(6):
  try:
   r=orig(url,**kw)
   if r.status_code in (429,500,502,503,504):err=RuntimeError(f'HTTP {r.status_code}')
   else:r.raise_for_status();p.write_bytes(r.content);return r
  except Exception as e:err=e
  time.sleep(min(2**n,20))
 raise err
requests.get=safe_get

def fetch_month(interval,month):
 name=f'BTCUSDT-{interval}-{month}.zip';p=K/name
 if not p.exists():
  url=f'https://data.binance.vision/data/futures/um/monthly/klines/BTCUSDT/{interval}/{name}'
  for n in range(5):
   try:
    r=orig(url,timeout=30);r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:z.testzip()
    p.write_bytes(r.content);break
   except Exception:
    if n==4:raise
    time.sleep(2**n)
 return interval,month,p
months=pd.period_range('2023-12','2025-12',freq='M')
jobs=[(freq,str(month)) for freq in ('1h','5m') for month in months]
files={'1h':[],'5m':[]}
with ThreadPoolExecutor(max_workers=8) as pool:
 futures=[pool.submit(fetch_month,*job) for job in jobs]
 for i,f in enumerate(as_completed(futures),1):
  interval,month,p=f.result();files[interval].append((month,p))
  if i%10==0 or i==len(jobs):print('monthly klines',i,'/',len(jobs),flush=True)
klines={}
for interval,items in files.items():
 frames=[]
 for month,p in sorted(items):
  with zipfile.ZipFile(p) as z:
   with z.open(z.namelist()[0]) as f:df=pd.read_csv(f)
  df['date']=pd.to_datetime(df['open_time'],unit='ms')
  for col in ('open','high','low','close','volume','taker_buy_volume'):df[col]=pd.to_numeric(df[col])
  frames.append(df.set_index('date')[['open','high','low','close','volume','taker_buy_volume']])
 d=pd.concat(frames).sort_index();klines[interval]=d.loc[~d.index.duplicated(keep='last')]
 print(interval,'klines',len(klines[interval]),klines[interval].index.min(),klines[interval].index.max(),flush=True)
def fetch_day(day):
 date=day.strftime('%Y-%m-%d');name=f'BTCUSDT-metrics-{date}.zip';p=MET/name
 if p.exists() and p.stat().st_size>0:return p
 url=f'https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/{name}'
 for n in range(5):
  try:
   r=orig(url,timeout=30)
   if r.status_code==404:return None
   r.raise_for_status()
   with zipfile.ZipFile(io.BytesIO(r.content)) as z:z.testzip()
   p.write_bytes(r.content);return p
  except Exception:
   if n==4:raise
   time.sleep(2**n)

with ThreadPoolExecutor(max_workers=8) as pool:
 day_jobs=[pool.submit(fetch_day,day) for day in pd.date_range('2023-12-01','2025-12-31',freq='D')]
 for i,f in enumerate(as_completed(day_jobs),1):
  f.result()
  if i%100==0 or i==len(day_jobs):print('daily metrics',i,'/',len(day_jobs),flush=True)
raw=[]
for p in sorted(MET.glob('BTCUSDT-metrics-*.zip')):
 with zipfile.ZipFile(p) as z:
  with z.open(z.namelist()[0]) as f:d=pd.read_csv(f)
 d['create_time']=pd.to_datetime(d['create_time']);raw.append(d.set_index('create_time')[[c for c in ('sum_open_interest_value','long_short_ratio') if c in d.columns]])
raw=pd.concat(raw).sort_index();raw=raw.loc[~raw.index.duplicated(keep='last')]
M.download_metrics=lambda symbol,start,end,freq,session=None:raw.resample(freq).last()
M.fetch_klines_complete=lambda symbol,start,end,interval='1h':klines[interval].loc[pd.to_datetime(start,unit='ms'):pd.to_datetime(end,unit='ms')].copy()
for interval,window in [('1h',720),('5m',8640)]:
 cfg=M.DatasetConfig(interval=interval,funding_window=window)
 print('building',interval,flush=True)
 df=M.build_full_dataset(cfg);tr,te=M.split_train_test(df,cfg)
 if tr.empty or te.empty:raise RuntimeError(f'{interval} empty')
 paths=M.save_datasets(tr,te,cfg,DATA_BTC)
 print(interval,'TRAIN',len(tr),tr.index.min(),tr.index.max(),'TEST',len(te),te.index.min(),te.index.max(),flush=True)
 for key,p in paths.items():print(key,p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
with (B/'download_klines_manifest.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['interval','month','file','sha256'])
 for interval,items in files.items():
  for month,p in sorted(items):w.writerow([interval,month,p.name,hashlib.sha256(p.read_bytes()).hexdigest()])
with (B/'download_metrics_manifest.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['file','sha256'])
 for p in sorted(MET.glob('BTCUSDT-metrics-*.zip')):w.writerow([p.name,hashlib.sha256(p.read_bytes()).hexdigest()])
print('DONE',flush=True)
