"""Educational inference only. No prediction history and no raw request logging."""
import json
from hashlib import sha256
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

OUT = Path(__file__).resolve().parents[1] / 'artifacts'


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf-8'))


metadata = read('metadata.json')
cases = read('cases.json')
path = OUT / 'breast_cancer_svm.joblib'
if metadata['sklearn_version'] != sklearn.__version__ or sha256(path.read_bytes()).hexdigest() != metadata['model_sha256']:
    raise RuntimeError('Model version or checksum mismatch. Run python scripts/train.py.')
model = joblib.load(path)
names = metadata['feature_names']
if list(model.feature_names_in_) != names or list(model.classes_) != [0, 1] or len(names) != 30:
    raise RuntimeError('Feature or class schema mismatch')
app = FastAPI(title='Breast Cancer SVM API',version=metadata['model_version'],
              description=metadata['warning'])


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid',json_schema_extra={'example':read('sample_request.json')})
    features: dict[str, Annotated[float, Field(strict=True, allow_inf_nan=False)]]


class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    probability_malignant: float
    probability_benign: float
    model_version: str
    warning: str


@app.exception_handler(RequestValidationError)
async def invalid(request: Request, exc: RequestValidationError):
    # Exclude raw values, including non-JSON floats, from error responses.
    return JSONResponse(status_code=422, content={'detail':[
        {'loc':list(e['loc']),'type':e['type']} for e in exc.errors()]})


@app.get('/')
def root(request: Request):
    if 'text/html' in request.headers.get('accept', ''):
        return demo()
    return dict(service=app.title, demo='/demo', docs='/docs', warning=metadata['warning'])


@app.get('/demo',include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).with_name('index.html'))


@app.get('/health')
def health():
    return dict(status='ok',model_loaded=model is not None,model_version=app.version)


@app.get('/metadata')
def info():
    return metadata


@app.get('/cases')
def examples():
    return cases


@app.post('/predict',response_model=PredictionResponse)
def predict(payload: PredictionRequest):
    features = payload.features
    missing = sorted(set(names)-features.keys())
    extra = sorted(features.keys()-set(names))
    if missing or extra:
        raise HTTPException(422,detail=dict(missing=missing,extra=extra))
    outside = [k for k,(lo,hi) in metadata['bounds'].items() if not lo <= features[k] <= hi]
    if outside:
        raise HTTPException(422,detail={'outside_dataset_range':outside})
    x = pd.DataFrame([[features[k] for k in names]],columns=names)
    label = int(model.predict(x)[0])
    proba = dict(zip(model.classes_,model.predict_proba(x)[0]))
    return PredictionResponse(predicted_class=label,predicted_label=metadata['class_mapping'][str(label)],
        probability_malignant=proba[0],probability_benign=proba[1],
        model_version=app.version,warning=metadata['warning'])
