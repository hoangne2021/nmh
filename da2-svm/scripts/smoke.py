"""Run against a local or Render FastAPI deployment with public WDBC samples only."""
from pathlib import Path
import json
import sys
import httpx

url=(sys.argv[1] if len(sys.argv)>1 else 'http://127.0.0.1:8000').rstrip('/')
folder=Path(__file__).resolve().parents[1]/'artifacts'
with httpx.Client(base_url=url, timeout=90, trust_env=not url.startswith(('http://127.0.0.1:', 'http://localhost:'))) as c:
    home=c.get('/', headers={'Accept':'text/html'})
    home.raise_for_status()
    assert 'Phân loại mẫu khối u vú' in home.text
    print('Home',home.status_code)
    for path in ['/health','/metadata','/openapi.json','/docs','/demo']:
        r=c.get(path)
        r.raise_for_status()
        print(path,r.status_code)
        if path=='/health':
            assert r.json()['model_loaded'] and r.json()['model_version']=='1.0.0'
        if path=='/metadata':
            assert len(r.json()['feature_names'])==30
    for name,label in [('sample_request',0),('benign',1),('missed',1),('false_alarm',0)]:
        body=json.loads((folder/(name+'.json')).read_text())
        r=c.post('/predict',json=body)
        assert r.status_code==200 and r.json()['predicted_class']==label
        assert r.json()['model_version']=='1.0.0'
        print(name,r.status_code,r.json()['predicted_label'])
    del body['features']['mean radius']
    r=c.post('/predict',json=body)
    assert r.status_code==422 and 'mean radius' in r.json()['detail']['missing']
    print('Missing field',r.status_code)
