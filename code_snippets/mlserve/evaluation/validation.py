from sklearn.model_selection import cross_val_score, TimeSeriesSplit
import pandas as pd
import numpy as np
from sklearn import clone

from ..data.common import save_pandas_data


class Submission:
    def __init__(self, pred: pd.Series, id: pd.Series, target_col='target',
                 saving_kwargs={'index': False, 'dtypes': {}}, preprocessor=None) -> None:
        self.submission = None
        self.pred = pred
        self.id = id
        self.saving_kwargs = saving_kwargs
        self.target_col = target_col    

        self._preprocess_pred(preprocessor=preprocessor)
        self._construct_submission()

    def _preprocess_pred(self, preprocessor=None):
        if preprocessor is not None:
            self.pred = preprocessor(self.pred, self.id)

    def _construct_submission(self):
        sub = pd.concat([self.id, self.pred], axis=1)
        sub.columns = ['id', self.target_col]
        self.submission = sub

    def save_submission(self, path, dtypes=None):
        dtypes = self.saving_kwargs.get('dtypes', {})
        self.submission = self.submission.astype(dtypes)
        save_pandas_data(self.submission, path, **self.saving_kwargs)

class Validation:
    def __init__(self, train, val, model, target_col,
                 scorer, cv=5):

        self.set_model(model)
        self.set_data(train, val)
        self.target = target_col
        self.scorer = scorer
        self.cv = cv

    def _reset_model(self):
        self.model = clone(self.model)

    def set_model(self, model):
        self.model = model

    def set_data(self, train, val):
        self.train = train
        self.val = val
        # Order matters for tm split!
        self.data = pd.concat([train, val])

    def run_split(self):
        self.model.fit(self.train.drop(columns=self.target), self.train[self.target])
        return self.scorer(self.model, self.val.drop(columns=self.target), self.val[self.target])

    def run_cross_validation(self):
        return cross_val_score(self.model, self.data.drop(columns=self.target), 
                               self.data[self.target], cv=self.cv, scoring=self.scorer)

    def run_tm_split(self):
        tscv = TimeSeriesSplit(n_splits=self.cv)
        res = np.zeros(self.cv)
  
        for i, (train_index, val_index) in enumerate(tscv.split(self.data)):
            self.model.fit(self.data.iloc[train_index].drop(columns=self.target), 
                           self.data.iloc[train_index][self.target])
            
            ypred = self.model.predict(self.data.iloc[val_index].drop(columns=self.target))
            res[i] = self.scorer(ypred, self.data.iloc[val_index][self.target])
        
        return res