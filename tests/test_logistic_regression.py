"""Verifikasi numerik, regularisasi, dan integrasi dengan data sintetis."""
import tempfile
import unittest
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from src.models.base import NotFittedError
from src.models.logistic_regression import LogisticRegressionScratch
from src.preprocessing import build_classification_pipeline
from src.evaluation import CLASSIFICATION_METRICS, StratifiedKFold, cross_validate

class TestLogisticRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, cls.y = make_classification(n_samples=250, n_features=6, n_informative=4,
            n_redundant=0, class_sep=0.7, random_state=42)
        cls.X = StandardScaler().fit_transform(X)

    def model(self, **kw):
        args = dict(learning_rate=0.3, max_iter=12000, tol=1e-9, random_state=42)
        args.update(kw)
        return LogisticRegressionScratch(**args)

    def test_matches_sklearn(self):
        for penalty in [None, 'l1', 'l2', 'elasticnet']:
            with self.subTest(penalty=penalty):
                model = self.model(penalty=penalty, C=0.1).fit(self.X, self.y)
                params = dict(penalty=penalty, C=0.1, solver='saga', max_iter=20000, tol=1e-10, random_state=42)
                if penalty == 'elasticnet': params['l1_ratio'] = 0.5
                ref = LogisticRegression(**params).fit(self.X, self.y)
                self.assertTrue(model.converged_)
                np.testing.assert_allclose(model.predict_proba(self.X), ref.predict_proba(self.X), atol=2e-6)
                np.testing.assert_allclose(model.coef_, ref.coef_, atol=2e-5)
                self.assertTrue(np.all(np.diff(model.history_['loss']) <= 1e-12))

    def test_gradient_and_sparsity(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            model = self.model(penalty='l2', C=0.3, max_iter=1).fit(self.X,self.y)
        w = np.linspace(-0.2,0.3,6); b = 0.1; eps = 1e-6
        analytic, grad_b = model._smooth_gradient(self.X, self.y, w, b, model.l2_strength_)
        numeric_b = (model._objective(self.X, self.y, w, b + eps)
                     - model._objective(self.X, self.y, w, b - eps)) / (2 * eps)
        self.assertAlmostEqual(grad_b, numeric_b, places=8)
        numeric = np.zeros_like(w)
        for j in range(len(w)):
            step = np.zeros_like(w); step[j] = eps
            numeric[j] = (model._objective(self.X,self.y,w+step,b)-model._objective(self.X,self.y,w-step,b))/(2*eps)
        np.testing.assert_allclose(analytic,numeric,atol=1e-8)
        model = self.model(penalty='l1', C=1e-5).fit(self.X,self.y)
        np.testing.assert_array_equal(model.coef_,0.)

    def test_labels_save_load_clone(self):
        y = np.where(self.y==1,'phishing','legitimate')
        model = self.model().fit(pd.DataFrame(self.X),y)
        self.assertEqual(model.predict(self.X).ndim,1)
        p = model.predict_proba(self.X)
        self.assertTrue(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())
        np.testing.assert_allclose(p.sum(axis=1), 1)
        np.testing.assert_array_equal(model.classes_, ['legitimate', 'phishing'])
        np.testing.assert_array_equal(model.predict(self.X), model.classes_[p.argmax(axis=1)])
        with tempfile.TemporaryDirectory() as d:
            path = model.save(Path(d)/'lr.pkl')
            loaded = LogisticRegressionScratch.load(path)
            np.testing.assert_array_equal(model.predict_proba(self.X),loaded.predict_proba(self.X))
        clone = model.clone()
        self.assertEqual(clone.get_params(),model.get_params())
        self.assertFalse(clone.is_fitted)
        with self.assertRaises(NotFittedError): clone.predict(self.X)

    def test_minibatch(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            a = self.model(batch_size=32,max_iter=80).fit(self.X,self.y)
            b = self.model(batch_size=32,max_iter=80).fit(self.X,self.y)
        np.testing.assert_array_equal(a.coef_,b.coef_)
        self.assertLess(a.history_['loss'][-1],a.history_['loss'][0])

    def test_validation_and_stability(self):
        np.testing.assert_array_equal(self.model()._sigmoid(np.array([-1000.,1000.])),[0.,1.])
        for kw in [dict(C=0),dict(l1_ratio=2),dict(learning_rate=-1),dict(batch_size=0),dict(max_iter=0)]:
            with self.assertRaises(ValueError): self.model(**kw).fit(self.X,self.y)
        with self.assertRaises(ValueError): self.model().fit(self.X,np.zeros(len(self.y)))
        X = self.X.copy(); X[0,0] = np.nan
        with self.assertRaises(ValueError): self.model().fit(X,self.y)

    def test_harness_pipeline(self):
        X = pd.DataFrame(self.X.copy(),columns=[f'f{i}' for i in range(6)])
        X.loc[0,'f0'] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result = cross_validate(self.model(penalty='l2',max_iter=1000,tol=1e-6),X,self.y,
                cv=StratifiedKFold(3,random_state=42),metrics=CLASSIFICATION_METRICS,
                preprocessor=build_classification_pipeline())
        self.assertTrue(np.isfinite(result.scores['roc_auc']).all())
        self.assertGreater(result.mean('roc_auc'),0.65)

if __name__ == '__main__': unittest.main()
