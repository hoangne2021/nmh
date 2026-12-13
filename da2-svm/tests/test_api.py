import json
import pytest
from fastapi.testclient import TestClient
from app.main import app, cases, metadata, OUT
import csv

client = TestClient(app)
valid = cases[0]['features']


@pytest.mark.parametrize('path',['/','/health','/metadata','/cases','/docs','/redoc','/openapi.json','/demo'])
def test_get(path):
    assert client.get(path).status_code == 200


def test_schema():
    assert client.get('/health').json()['model_loaded']
    meta = client.get('/metadata').json()
    assert len(set(meta['feature_names'])) == 30 and meta['class_mapping']=={'0':'malignant','1':'benign'}


def test_regression():
    with (OUT/'holdout.csv').open() as f:
        reference = list(csv.DictReader(f))
    assert len(cases) == len(reference) == 114
    for case, row in zip(cases,reference):
        r = client.post('/predict',json={'features':dict(reversed(case['features'].items()))})
        assert r.status_code == 200
        p = r.json()
        assert case['id'] == int(row['index'])
        assert p['predicted_class'] == int(row['predicted'])
        assert p['predicted_label'] == metadata['class_mapping'][row['predicted']]
        assert p['model_version']=='1.0.0' and p['warning']
        assert p['probability_malignant'] == pytest.approx(float(row['p_malignant']), abs=1e-10)
        assert p['probability_malignant']+p['probability_benign'] == pytest.approx(1)


@pytest.mark.parametrize('bad', [None,False,'10',[],{},-1,1e20])
def test_bad_value(bad):
    assert client.post('/predict', json={'features':{**valid,'mean radius':bad}}).status_code == 422


@pytest.mark.parametrize('bad',['NaN','Infinity','-Infinity','1e999'])
def test_nonfinite(bad):
    body=json.dumps({'features':{**valid,'mean radius':'BAD'}}).replace('"BAD"',bad)
    assert client.post('/predict',content=body,headers={'Content-Type':'application/json'}).status_code==422


@pytest.mark.parametrize('op',['missing','extra'])
def test_schema_error(op):
    data=valid.copy()
    if op=='extra':
        data['unknown']=10
    else:
        del data['mean area']
    r=client.post('/predict',json={'features':data})
    assert r.status_code==422 and len(r.json()['detail'][op])==1


@pytest.mark.parametrize('body',[{}, {'features':valid,'name':'test'}, {'features':[]},None])
def test_bad_body(body):
    assert client.post('/predict',json=body).status_code==422


def test_landing_page():
    assert client.get('/').json()['demo'] == '/demo'
    browser = client.get('/', headers={'Accept':'text/html'})
    assert browser.status_code == 200 and 'Phân loại mẫu khối u vú' in browser.text
