"""Train once, evaluate the locked model, export Python and portable parameters."""
from pathlib import Path
from importlib.metadata import version
from hashlib import sha256
import json
import platform
import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, recall_score, precision_score, f1_score,
                             roc_auc_score, average_precision_score, confusion_matrix,
                             classification_report, brier_score_loss)

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / 'artifacts'
SEED = 42


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False),
                            encoding='utf-8')


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    ds = load_breast_cancer(as_frame=True)
    X, y = ds.data, ds.target
    assert list(ds.target_names) == ['malignant', 'benign']
    assert X.shape == (569, 30) and np.isfinite(X.values).all()
    train, test, a, b = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
    pipe = Pipeline([('scaler', StandardScaler()),
                     ('svc', SVC(kernel='rbf', probability=True, class_weight='balanced',
                                 random_state=SEED))])
    grid = {'svc__C': [.1, 1, 10, 100], 'svc__gamma': ['scale', .001, .01, .1]}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(pipe, grid, cv=cv, scoring='recall_macro',
                          refit=True, n_jobs=2, return_train_score=True)
    search.fit(train, a)
    model = search.best_estimator_
    scaler, svc = model['scaler'], model['svc']
    pred = model.predict(test)
    p = model.predict_proba(test)[:, list(svc.classes_).index(0)]
    metrics = dict(accuracy=accuracy_score(b, pred), sensitivity=recall_score(b, pred, pos_label=0),
                   specificity=recall_score(b, pred, pos_label=1),
                   precision=precision_score(b, pred, pos_label=0), f1=f1_score(b, pred, pos_label=0),
                   roc_auc=roc_auc_score(b == 0, p), average_precision=average_precision_score(b == 0, p),
                   brier=brier_score_loss(b == 0, p), confusion_matrix=confusion_matrix(b,pred,labels=[0,1]).tolist(),
                   train_macro=recall_score(a,model.predict(train),average='macro'),
                   cv_macro=search.best_score_, cv_std=search.cv_results_['std_test_score'][search.best_index_],
                   test_macro=recall_score(b,pred,average='macro'))
    print(search.best_params_, metrics)
    report = classification_report(b,pred,target_names=ds.target_names,output_dict=True)
    save('classification_report.json', report)
    pd.DataFrame(search.cv_results_).sort_values('rank_test_score').to_csv(OUT/'grid.csv',index=False)
    X.describe().T.to_csv(OUT/'summary.csv')
    table = pd.DataFrame(dict(index=test.index, actual=b.values, predicted=pred, p_malignant=p))
    table.to_csv(OUT/'holdout.csv',index=False)
    print(table[table.actual!=table.predicted])
    # Numeric bounds cover the public benchmark. They are not clinical reference intervals.
    model_path = OUT/'breast_cancer_svm.joblib'
    joblib.dump(model,model_path,compress=3)
    meta = dict(model_name='breast-cancer-svm-rbf',model_version='1.0.0',seed=SEED,
                class_mapping=dict(enumerate(ds.target_names.tolist())),feature_names=X.columns.tolist(),
                best_params=search.best_params_, support=svc.n_support_.tolist(), metrics=metrics,
                dataset='sklearn.datasets.load_breast_cancer',dataset_sha256=sha256(ds.frame.to_csv(index=False).encode()).hexdigest(),
                train_counts=a.value_counts().sort_index().tolist(),test_counts=b.value_counts().sort_index().tolist(),
                bounds={k:[float(X[k].min()),float(X[k].max())] for k in X},
                sklearn_version=version('scikit-learn'),python=platform.python_version(),
                packages={k:version(k) for k in ('numpy','scipy','pandas','scikit-learn','joblib')},
                training_script_sha256=digest(Path(__file__)),model_sha256=digest(model_path),
                warning='Chỉ dùng cho học tập. Không dùng để chẩn đoán hoặc điều trị. Không nhập dữ liệu bệnh nhân.')
    save('metadata.json',meta)
    save('parameters.json',dict(mu=scaler.mean_.tolist(),sd=scaler.scale_.tolist(),
         vectors=svc.support_vectors_.tolist(),alpha=svc.dual_coef_[0].tolist(),
         bias=float(svc.intercept_[0]), gamma=float(svc._gamma), A=float(svc.probA_[0]),B=float(svc.probB_[0])))
    cases=[]
    for i in range(len(test)):
        cases.append(dict(id=int(test.index[i]),actual=int(b.iloc[i]),features=test.iloc[i].to_dict()))
    save('cases.json', cases)
    for label, target, prediction in [('sample_request',0,0),('benign',1,1),('missed',0,1),('false_alarm',1,0)]:
        match = np.flatnonzero((b.values==target)&(pred==prediction))
        if match.size:
            case=cases[int(match[0])]
            save(label+'.json',{'features':case['features']})
            print(label,case['id'],p[match[0]])
    print(meta['support'],meta['train_counts'],meta['test_counts'])
    print(X.groupby(y)[['mean radius','mean area','mean smoothness','mean texture']].median())


if __name__ == '__main__':
    main()
