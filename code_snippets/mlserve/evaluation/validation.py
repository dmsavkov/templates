from sklearn.model_selection import cross_val_score, TimeSeriesSplit
import pandas as pd
import numpy as np


class Submission:
    def __init__(self, pred: pd.DataFrame, id: pd.DataFrame, processor=None) -> None:
        self.submission = None
        self.pred = pred
        self.id = id

        self._handle_pred(processor=processor)
        self._handle_submission()

    def _handle_pred(self, processor=None):
        if processor is not None:
            self.pred = processor(self.pred, self.id)

    def _handle_submission(self):
        self.submission = pd.concat([self.id, self.pred], axis=1)

    def save_submission(self, path, dtypes=None):
        if dtypes is not None:
            self.submission = self.submission.astype(dtypes)

        self.submission.to_csv(path, index=False)

class Validation:
    def __init__(self, train, val, model, target_col,
                 scorer, cv=5):
        self.train = train
        self.val = val

        # Order matters for tm split!
        self.data = pd.concat([train, val])
        self.model = model
        self.target = target_col
        self.scorer = scorer
        self.cv = cv

    def run_split(self):
        self.model.fit(self.train.drop(columns=self.target), self.train[self.target])
        ypred = self.model.predict(self.val.drop(columns=self.target))
        return self.scorer(ypred, self.val[self.target])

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