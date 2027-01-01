import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as mpl
from itertools import product

from sklearn.datasets import make_classification
from sklearn.metrics import log_loss, accuracy_score
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier


# ==============================================================================
# Snippet 7.3 (giản lược tương thích Python 3): PurgedKFold
# ==============================================================================
class PurgedKFold(KFold):
    """
    Mở rộng KFold để xử lý nhãn có khoảng thời gian chồng lấp (t1) và embargo.
    """
    def __init__(self, n_splits=3, t1=None, pctEmbargo=0.):
        if not isinstance(t1, pd.Series):
            raise ValueError('Label Through Dates must be a pd.Series')
        super().__init__(n_splits=n_splits, shuffle=False, random_state=None)
        self.t1 = t1
        self.pctEmbargo = pctEmbargo

    def split(self, X, y=None, groups=None):
        if (X.index == self.t1.index).sum() != len(self.t1):
            raise ValueError('X and ThruDateValues must have the same index')
        indices = np.arange(X.shape[0])
        mbrg = int(X.shape[0] * self.pctEmbargo)
        test_starts = [(i[0], i[-1] + 1) for i in np.array_split(indices, self.n_splits)]
        for i, j in test_starts:
            t0 = self.t1.index[i]  # thời điểm bắt đầu tập test
            test_indices = indices[i:j]
            maxT1Idx = self.t1.index.searchsorted(self.t1.iloc[test_indices].max())
            train_indices = self.t1.index.searchsorted(self.t1[self.t1 <= t0].index)
            if maxT1Idx < X.shape[0]:  # train bên phải (kèm embargo)
                train_indices = np.concatenate((train_indices, indices[maxT1Idx + mbrg:]))
            yield train_indices, test_indices


# ==============================================================================
# Snippet 7.4: cvScore (tương thích sklearn & pandas mới)
# ==============================================================================
def cvScore(clf, X, y, sample_weight, scoring='neg_log_loss', t1=None, cv=None,
            cvGen=None, pctEmbargo=None):
    if scoring not in ['neg_log_loss', 'accuracy']:
        raise Exception('wrong scoring method.')
    if cvGen is None:
        cvGen = PurgedKFold(n_splits=cv, t1=t1, pctEmbargo=pctEmbargo)
    score = []
    for train, test in cvGen.split(X=X):
        fit = clf.fit(
            X=X.iloc[train, :],
            y=y.iloc[train],
            sample_weight=sample_weight.iloc[train].values
        )
        if scoring == 'neg_log_loss':
            prob = fit.predict_proba(X.iloc[test, :])
            score_ = -log_loss(
                y.iloc[test], prob,
                sample_weight=sample_weight.iloc[test].values,
                labels=clf.classes_
            )
        else:
            pred = fit.predict(X.iloc[test, :])
            score_ = accuracy_score(
                y.iloc[test], pred,
                sample_weight=sample_weight.iloc[test].values
            )
        score.append(score_)
    return np.array(score)


# ==============================================================================
# Snippet 8.2: Tính Feature Importance theo MDI
# ==============================================================================
def featImpMDI(fit, featNames):
    df0 = {i: tree.feature_importances_ for i, tree in enumerate(fit.estimators_)}
    df0 = pd.DataFrame.from_dict(df0, orient='index')
    df0.columns = featNames
    df0 = df0.replace(0, np.nan)  # vì max_features = 1
    imp = pd.concat({
        'mean': df0.mean(),
        'std': df0.std() * df0.shape[0]**-0.5
    }, axis=1)
    imp /= imp['mean'].sum()
    return imp


# ==============================================================================
# Snippet 8.3: Tính Feature Importance theo MDA
# ==============================================================================
def featImpMDA(clf, X, y, cv, sample_weight, t1, pctEmbargo, scoring='neg_log_loss'):
    if scoring not in ['neg_log_loss', 'accuracy']:
        raise Exception('wrong scoring method.')
    cvGen = PurgedKFold(n_splits=cv, t1=t1, pctEmbargo=pctEmbargo)
    scr0, scr1 = pd.Series(dtype=float), pd.DataFrame(columns=X.columns, dtype=float)

    for i, (train, test) in enumerate(cvGen.split(X=X)):
        X0, y0, w0 = X.iloc[train, :], y.iloc[train], sample_weight.iloc[train]
        X1, y1, w1 = X.iloc[test, :], y.iloc[test], sample_weight.iloc[test]
        fit = clf.fit(X=X0, y=y0, sample_weight=w0.values)

        if scoring == 'neg_log_loss':
            prob = fit.predict_proba(X1)
            scr0.loc[i] = -log_loss(y1, prob, sample_weight=w1.values, labels=clf.classes_)
        else:
            pred = fit.predict(X1)
            scr0.loc[i] = accuracy_score(y1, pred, sample_weight=w1.values)

        for j in X.columns:
            X1_ = X1.copy(deep=True)
            np.random.shuffle(X1_[j].values)
            if scoring == 'neg_log_loss':
                prob = fit.predict_proba(X1_)
                scr1.loc[i, j] = -log_loss(y1, prob, sample_weight=w1.values, labels=clf.classes_)
            else:
                pred = fit.predict(X1_)
                scr1.loc[i, j] = accuracy_score(y1, pred, sample_weight=w1.values)

    imp = (-scr1).add(scr0, axis=0)
    if scoring == 'neg_log_loss':
        imp = imp / -scr1
    else:
        imp = imp / (1. - scr1)
    imp = pd.concat({
        'mean': imp.mean(),
        'std': imp.std() * imp.shape[0]**-0.5
    }, axis=1)
    return imp, scr0.mean()


# ==============================================================================
# Snippet 8.4: Tính Feature Importance theo SFI
# ==============================================================================
def auxFeatImpSFI(featNames, clf, trnsX, cont, scoring, cvGen):
    imp = pd.DataFrame(columns=['mean', 'std'], dtype=float)
    for featName in featNames:
        df0 = cvScore(
            clf,
            X=trnsX[[featName]],
            y=cont['bin'],
            sample_weight=cont['w'],
            scoring=scoring,
            cvGen=cvGen
        )
        imp.loc[featName, 'mean'] = df0.mean()
        imp.loc[featName, 'std'] = df0.std() * df0.shape[0]**-0.5
    return imp


# ==============================================================================
# Snippet 8.7: Tạo tập dữ liệu giả lập (ĐÃ SỬA DatetimeIndex -> date_range)
# ==============================================================================
def getTestData(n_features=40, n_informative=10, n_redundant=10, n_samples=10000):
    trnsX, cont = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        random_state=0,
        shuffle=False
    )
    # SỬA LỖI: dùng pd.date_range thay vì pd.DatetimeIndex(periods=..., end=...)
    df0 = pd.date_range(
        periods=n_samples,
        freq=pd.tseries.offsets.BDay(),
        end=pd.Timestamp.today()
    )
    trnsX = pd.DataFrame(trnsX, index=df0)
    cont = pd.Series(cont, index=df0).to_frame('bin')

    col_names = (
        ['I_' + str(i) for i in range(n_informative)] +
        ['R_' + str(i) for i in range(n_redundant)]
    )
    col_names += ['N_' + str(i) for i in range(n_features - len(col_names))]
    trnsX.columns = col_names
    cont['w'] = 1. / cont.shape[0]
    cont['t1'] = pd.Series(cont.index, index=cont.index)
    return trnsX, cont


# ==============================================================================
# Snippet 8.8: Gọi tính Feature Importance (ĐÃ SỬA base_estimator -> estimator)
# ==============================================================================
def featImportance(trnsX, cont, n_estimators=1000, cv=10, max_samples=1.,
                   numThreads=1, pctEmbargo=0, scoring='accuracy',
                   method='SFI', minWLeaf=0., **kargs):
    n_jobs = (-1 if numThreads > 1 else 1)
    clf = DecisionTreeClassifier(
        criterion='entropy',
        max_features=1,
        class_weight='balanced',
        min_weight_fraction_leaf=minWLeaf
    )
    # Tương thích sklearn mới (estimator) và cũ (base_estimator)
    try:
        clf = BaggingClassifier(
            estimator=clf,
            n_estimators=n_estimators,
            max_features=1.,
            max_samples=max_samples,
            oob_score=True,
            n_jobs=n_jobs
        )
    except TypeError:
        clf = BaggingClassifier(
            base_estimator=clf,
            n_estimators=n_estimators,
            max_features=1.,
            max_samples=max_samples,
            oob_score=True,
            n_jobs=n_jobs
        )

    fit = clf.fit(X=trnsX, y=cont['bin'], sample_weight=cont['w'].values)
    oob = fit.oob_score_

    if method == 'MDI':
        imp = featImpMDI(fit, featNames=trnsX.columns)
        oos = cvScore(
            clf, X=trnsX, y=cont['bin'], cv=cv,
            sample_weight=cont['w'], t1=cont['t1'],
            pctEmbargo=pctEmbargo, scoring=scoring
        ).mean()
    elif method == 'MDA':
        imp, oos = featImpMDA(
            clf, X=trnsX, y=cont['bin'], cv=cv,
            sample_weight=cont['w'], t1=cont['t1'],
            pctEmbargo=pctEmbargo, scoring=scoring
        )
    elif method == 'SFI':
        cvGen = PurgedKFold(n_splits=cv, t1=cont['t1'], pctEmbargo=pctEmbargo)
        oos = cvScore(
            clf, X=trnsX, y=cont['bin'],
            sample_weight=cont['w'], scoring=scoring, cvGen=cvGen
        ).mean()
        imp = auxFeatImpSFI(
            featNames=trnsX.columns, clf=clf,
            trnsX=trnsX, cont=cont, scoring=scoring, cvGen=cvGen
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    return imp, oob, oos


# ==============================================================================
# Snippet 8.10: Vẽ & hiển thị biểu đồ Feature Importance
# ==============================================================================
def plotFeatImportance(pathOut, imp, oob, oos, method, tag=0, simNum=0, **kargs):
    mpl.figure(figsize=(10, max(4, imp.shape[0] / 5.)))
    imp = imp.sort_values('mean', ascending=True)
    ax = imp['mean'].plot(
        kind='barh', color='b', alpha=.25,
        xerr=imp['std'], error_kw={'ecolor': 'r'}
    )
    if method == 'MDI':
        mpl.xlim([0, imp.sum(axis=1).max()])
        mpl.axvline(1. / imp.shape[0], linewidth=1, color='r', linestyle='dotted')
    ax.get_yaxis().set_visible(False)
    for i, j in zip(ax.patches, imp.index):
        ax.text(
            i.get_width() / 2, i.get_y() + i.get_height() / 2, j,
            ha='center', va='center', color='black'
        )
    mpl.title(
        f'tag = {tag} | simNum = {simNum} | oob = {round(oob, 4)} | oos = {round(oos, 4)}'
    )
    os.makedirs(pathOut, exist_ok=True)
    mpl.savefig(os.path.join(pathOut, f'featImportance_{simNum}.png'), dpi=100)
    mpl.show()
    mpl.close()
    return


# ==============================================================================
# Snippet 8.9: Hàm chạy chính (ĐÃ SỬA lỗi indexing & Python 3)
# ==============================================================================
def testFunc(n_features=40, n_informative=10, n_redundant=10,
             n_estimators=1000, n_samples=10000, cv=10):
    trnsX, cont = getTestData(n_features, n_informative, n_redundant, n_samples)
    dict0 = {
        'minWLeaf': [0.],
        'scoring': ['accuracy'],
        'method': ['MDI', 'MDA', 'SFI'],
        'max_samples': [1.]
    }
    jobs = (dict(zip(dict0, i)) for i in product(*dict0.values()))
    out = []
    kargs = {
        'pathOut': './testFunc/',
        'n_estimators': n_estimators,
        'tag': 'testFunc',
        'cv': cv
    }
    for job in jobs:
        job['simNum'] = (
            f"{job['method']}_{job['scoring']}_"
            f"{job['minWLeaf']:.2f}_{job['max_samples']}"
        )
        print(f"Đang chạy: {job['simNum']} ...")
        kargs.update(job)
        imp, oob, oos = featImportance(trnsX=trnsX, cont=cont, **kargs)
        plotFeatImportance(imp=imp, oob=oob, oos=oos, **kargs)

        df0 = imp[['mean']] / imp['mean'].abs().sum()
        df0['type'] = [i[0] for i in df0.index]
        df0 = df0.groupby('type')['mean'].sum().to_dict()
        df0.update({'oob': oob, 'oos': oos})
        df0.update(job)
        out.append(df0)

    out = pd.DataFrame(out).sort_values(['method', 'scoring', 'minWLeaf', 'max_samples'])
    # SỬA LỖI: thêm ngoặc vuông kép [[...]] khi chọn nhiều cột DataFrame
    cols = ['method', 'scoring', 'minWLeaf', 'max_samples', 'I', 'R', 'N', 'oob', 'oos']
    out = out[cols]
    os.makedirs(kargs['pathOut'], exist_ok=True)
    out.to_csv(os.path.join(kargs['pathOut'], 'stats.csv'), index=False)
    print("Hoàn tất! Đã lưu kết quả tại ./testFunc/stats.csv")
    return out


if __name__ == '__main__':
    # Chạy nhanh kiểm tra (nếu muốn giống hệt sách thì tăng n_estimators=1000, n_samples=10000)
    results = testFunc(n_features=40, n_informative=10, n_redundant=10,
                       n_estimators=1000, n_samples=10000, cv=5)
    print(results)
