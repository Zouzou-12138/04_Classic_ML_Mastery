"""
集成学习模型封装模块
包含: Random Forest, GBDT, AdaBoost, XGBoost
"""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV
import xgboost as xgb
import joblib


class EnsembleModels:
    def __init__(self):
        self.models = {}

    def train_random_forest(self, X_train, y_train, params=None):
        """训练随机森林模型 (Bagging思想)"""
        if params:
            rf = RandomForestClassifier()
            gs = GridSearchCV(rf, param_grid=params, cv=2)
            gs.fit(X_train, y_train)
            self.models['rf_best'] = gs.best_estimator_
            return gs.best_estimator_, gs.best_params_
        else:
            rf = RandomForestClassifier(n_estimators=100)
            rf.fit(X_train, y_train)
            self.models['rf'] = rf
            return rf

    def train_gbdt(self, X_train, y_train, params=None):
        """训练梯度提升树 (Boosting思想 - 拟合负梯度)"""
        if params:
            gbdt = GradientBoostingClassifier()
            gs = GridSearchCV(gbdt, param_grid=params, cv=2)
            gs.fit(X_train, y_train)
            self.models['gbdt_best'] = gs.best_estimator_
            return gs.best_estimator_, gs.best_params_
        else:
            gbdt = GradientBoostingClassifier()
            gbdt.fit(X_train, y_train)
            self.models['gbdt'] = gbdt
            return gbdt

    def train_adaboost(self, X_train, y_train, base_estimator=None, n_estimators=200):
        """训练AdaBoost模型"""
        if base_estimator is None:
            base_estimator = DecisionTreeClassifier(max_depth=3)

        ada = AdaBoostClassifier(estimator=base_estimator, n_estimators=n_estimators, learning_rate=0.1)
        ada.fit(X_train, y_train)
        self.models['adaboost'] = ada
        return ada

    def train_xgboost(self, X_train, y_train, save_path=None):
        """训练XGBoost模型 (支持多分类)"""
        xgb_clf = xgb.XGBClassifier(
            max_depth=5,
            n_estimators=100,
            learning_rate=0.1,
            objective='multi:softmax',
            random_state=23
        )
        xgb_clf.fit(X_train, y_train)
        self.models['xgboost'] = xgb_clf

        if save_path:
            joblib.dump(xgb_clf, save_path)
            print(f"XGBoost模型已保存至: {save_path}")

        return xgb_clf