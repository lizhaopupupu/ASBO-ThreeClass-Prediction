# -*- coding: utf-8 -*-
"""
Screen feature-selection x classifier pipelines on 00_combined.xlsx.
Protocol: z-score (fit on train) -> SMOTE (train only) -> FS -> classifier.
Ranking metric: mean of macro-ovr AUC on original train set and internal tuning set.
Results appended incrementally to screen_results.csv (resumable).
"""
import os, sys, time, warnings, itertools
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import (VarianceThreshold, SelectKBest, SelectPercentile,
                                       f_classif, mutual_info_classif, RFE, SelectFromModel)
from sklearn.decomposition import PCA
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier, ExtraTreesClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis, LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

RNG = 42
OUT = 'screen_results.csv'

df = pd.read_excel('00_combined.xlsx')
CLIN = ['年龄','最高体温（℃）','WBC计数','血小板','Hb','中性粒细胞数','淋巴细胞数',
        'C反应蛋白','降钙素原','Na+','K+','Ca2+','Cl-','葡萄糖','凝血酶时间',
        '凝血酶原时间','部分凝血活酶时间','纤维蛋白原','性别编码']
FEATS = CLIN + ['rad_score','dl_score']

tr = df[df.dataset=='train']; tu = df[df.dataset=='tune']
Xtr_raw, ytr = tr[FEATS].values, tr['label'].values
Xtu, ytu = tu[FEATS].values, tu['label'].values

sc = StandardScaler().fit(Xtr_raw)
Xtr_s, Xtu_s = sc.transform(Xtr_raw), sc.transform(Xtu)
Xsm, ysm = SMOTE(random_state=RNG).fit_resample(Xtr_s, ytr)
NFEAT = Xsm.shape[1]

def make_fs(name):
    if name == 'none': return None
    if name == 'VarianceThreshold': return VarianceThreshold(0.0)
    if name == 'SelectKBest_f': return SelectKBest(f_classif, k=10)
    if name == 'SelectKBest_mi': return SelectKBest(mutual_info_classif, k=10)
    if name == 'SelectPercentile': return SelectPercentile(f_classif, 50)
    if name == 'RFE_LR': return RFE(LogisticRegression(max_iter=3000, random_state=RNG), n_features_to_select=10)
    if name == 'RFE_RF': return RFE(RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=RNG), n_features_to_select=10)
    if name == 'LASSO': return SelectFromModel(LogisticRegression(penalty='l1', solver='saga', max_iter=5000, random_state=RNG))
    if name == 'ElasticNet': return SelectFromModel(LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, max_iter=5000, random_state=RNG))
    if name == 'RF_importance': return SelectFromModel(RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RNG), threshold='median')
    if name == 'GB_importance': return SelectFromModel(GradientBoostingClassifier(random_state=RNG), threshold='median')
    if name.startswith('PCA'):
        k = int(name[3:])
        return PCA(n_components=min(k, NFEAT), random_state=RNG)
    raise ValueError(name)

def make_clf(name):
    if name == 'LR_L1': return LogisticRegression(penalty='l1', solver='saga', max_iter=5000, random_state=RNG)
    if name == 'LR_L2': return LogisticRegression(max_iter=3000, random_state=RNG)
    if name == 'LR_EN': return LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, max_iter=5000, random_state=RNG)
    if name == 'XGBoost': return XGBClassifier(n_estimators=300, tree_method='hist', n_jobs=-1, random_state=RNG, eval_metric='mlogloss')
    if name == 'LightGBM': return LGBMClassifier(n_estimators=300, n_jobs=-1, random_state=RNG, verbose=-1)
    if name == 'RandomForest': return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=RNG)
    if name == 'GradientBoosting': return GradientBoostingClassifier(n_estimators=300, random_state=RNG)
    if name == 'AdaBoost': return AdaBoostClassifier(n_estimators=200, random_state=RNG)
    if name == 'ExtraTrees': return ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=RNG)
    if name == 'CatBoost': return CatBoostClassifier(iterations=300, verbose=0, thread_count=-1, random_state=RNG, allow_writing_files=False)
    if name == 'kNN3': return KNeighborsClassifier(3, n_jobs=-1)
    if name == 'kNN5': return KNeighborsClassifier(5, n_jobs=-1)
    if name == 'kNN7': return KNeighborsClassifier(7, n_jobs=-1)
    if name == 'GaussianNB': return GaussianNB()
    if name == 'QDA': return QuadraticDiscriminantAnalysis()
    if name == 'LDA': return LinearDiscriminantAnalysis()
    if name == 'DecisionTree': return DecisionTreeClassifier(random_state=RNG)
    if name == 'MLP': return MLPClassifier(hidden_layer_sizes=(100,), max_iter=2000, early_stopping=True, random_state=RNG)
    if name == 'SVM_linear': return SVC(kernel='linear', probability=True, random_state=RNG)
    if name == 'SVM_RBF': return SVC(kernel='rbf', probability=True, random_state=RNG)
    raise ValueError(name)

FS_METHODS = ['none','VarianceThreshold','SelectKBest_f','SelectKBest_mi','SelectPercentile',
              'RFE_LR','RFE_RF','LASSO','ElasticNet','RF_importance','GB_importance',
              'PCA10','PCA25','PCA50']
CLFS = ['LR_L1','LR_L2','LR_EN','XGBoost','LightGBM','RandomForest','GradientBoosting',
        'AdaBoost','ExtraTrees','CatBoost','kNN3','kNN5','kNN7','GaussianNB','QDA',
        'LDA','DecisionTree','MLP','SVM_linear','SVM_RBF']

def macro_auc(y, proba):
    return roc_auc_score(y, proba, multi_class='ovr', average='macro')

done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT)
    done = set(zip(prev.fs, prev.clf))
    print('resuming:', len(done), 'combos done')

fout = open(OUT, 'a', encoding='utf-8')
if not done:
    fout.write('fs,clf,auc_train,auc_tune,score,n_feat_used,seconds\n')

combos = [(f, c) for f in FS_METHODS for c in CLFS if (f, c) not in done]
print('to run:', len(combos))
t0 = time.time()
for i, (fsn, clfn) in enumerate(combos, 1):
    t1 = time.time()
    try:
        fs = make_fs(fsn)
        if fs is None:
            Xtr_f, Xtu_f = Xsm, Xtu_s
        else:
            Xtr_f = fs.fit_transform(Xsm, ysm)
            Xtu_f = fs.transform(Xtu_s)
        clf = make_clf(clfn)
        clf.fit(Xtr_f, ysm)
        auc_tr = macro_auc(ytr, clf.predict_proba(fs.transform(Xtr_s) if fs else Xtr_s))
        auc_tu = macro_auc(ytu, clf.predict_proba(Xtu_f))
        fout.write(f'{fsn},{clfn},{auc_tr:.4f},{auc_tu:.4f},{(auc_tr+auc_tu)/2:.4f},{Xtr_f.shape[1]},{time.time()-t1:.1f}\n')
        fout.flush()
    except Exception as e:
        fout.write(f'{fsn},{clfn},,,,,{time.time()-t1:.1f}  # ERROR {type(e).__name__}\n')
        fout.flush()
    if i % 20 == 0:
        print(f'{i}/{len(combos)} elapsed {time.time()-t0:.0f}s')
fout.close()
print('DONE total', time.time()-t0)
