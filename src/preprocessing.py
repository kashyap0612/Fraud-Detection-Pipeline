import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom transformer to perform high-performance feature engineering on the IEEE-CIS dataset.
    Works for both batch training (Pandas DataFrame) and single request inference.
    """
    def __init__(self):
        self.card1_mean_amts = {}
        self.uid_mean_amts = {}
        self.uid_std_amts = {}
        self.overall_mean_amt = 135.0
        self.overall_std_amt = 230.0
        
    def _get_uid(self, df):
        # Construct a robust proxy for individual credit card/user
        c1 = df['card1'].fillna(0).astype(int).astype(str)
        c2 = df['card2'].fillna(0).astype(int).astype(str)
        c3 = df['card3'].fillna(0).astype(int).astype(str)
        c5 = df['card5'].fillna(0).astype(int).astype(str)
        addr1 = df['addr1'].fillna(0).astype(int).astype(str)
        return c1 + "_" + c2 + "_" + c3 + "_" + c5 + "_" + addr1

    def fit(self, X, y=None):
        # Compute overall stats
        self.overall_mean_amt = X['TransactionAmt'].mean()
        self.overall_std_amt = X['TransactionAmt'].std()
        if pd.isna(self.overall_mean_amt):
            self.overall_mean_amt = 135.0
        if pd.isna(self.overall_std_amt) or self.overall_std_amt == 0:
            self.overall_std_amt = 230.0
            
        # Group stats by card1
        self.card1_mean_amts = X.groupby('card1')['TransactionAmt'].mean().to_dict()
        
        # Group stats by card1_card2_card3_card5_addr1 (uid)
        uids = self._get_uid(X)
        temp_df = pd.DataFrame({'uid': uids, 'Amt': X['TransactionAmt']})
        
        self.uid_mean_amts = temp_df.groupby('uid')['Amt'].mean().to_dict()
        self.uid_std_amts = temp_df.groupby('uid')['Amt'].std().to_dict()
        
        return self
        
    def transform(self, X):
        X = X.copy()
        
        # 1. Time Features
        hours = (X['TransactionDT'] / 3600) % 24
        X['Transaction_Hour_sin'] = np.sin(2 * np.pi * hours / 24)
        X['Transaction_Hour_cos'] = np.cos(2 * np.pi * hours / 24)
        X['Transaction_Day'] = (X['TransactionDT'] / (3600 * 24)) % 7
        
        # 2. Transaction Amount Features
        X['TransactionAmt_log'] = np.log1p(X['TransactionAmt'])
        X['TransactionAmt_decimal'] = X['TransactionAmt'] % 1
        
        # 3. Card/User statistics
        # card1 amount ratio
        c1_mean = X['card1'].map(self.card1_mean_amts).fillna(self.overall_mean_amt)
        X['Amt_to_mean_card1'] = X['TransactionAmt'] / (c1_mean + 1e-5)
        
        # uid amount ratio and standard deviation ratio
        uids = self._get_uid(X)
        uid_mean = uids.map(self.uid_mean_amts).fillna(self.overall_mean_amt)
        uid_std = uids.map(self.uid_std_amts).fillna(self.overall_std_amt)
        
        X['Amt_to_mean_uid'] = X['TransactionAmt'] / (uid_mean + 1e-5)
        X['Amt_to_std_uid'] = (X['TransactionAmt'] - uid_mean) / (uid_std + 1e-5)
        
        # 4. Email matches
        p_email = X['P_emaildomain'].fillna('missing').astype(str)
        r_email = X['R_emaildomain'].fillna('missing').astype(str)
        X['email_match'] = (p_email == r_email).astype(int)
        
        # 5. DeviceInfo simplification
        if 'DeviceInfo' in X.columns:
            X['DeviceInfo_brand'] = X['DeviceInfo'].fillna('missing').astype(str).apply(lambda x: x.split()[0] if len(x.split()) > 0 else 'missing')
        else:
            X['DeviceInfo_brand'] = 'missing'
            
        # 6. id_31 Browser simplification
        if 'id_31' in X.columns:
            X['id_31_browser'] = X['id_31'].fillna('missing').astype(str).apply(lambda x: x.split()[0] if len(x.split()) > 0 else 'missing')
        else:
            X['id_31_browser'] = 'missing'
            
        return X

def get_preprocessing_pipeline(numerical_cols, categorical_cols):
    """
    Returns a ColumnTransformer pipeline that cleans and transforms features.
    """
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numerical_cols),
            ('cat', cat_pipeline, categorical_cols)
        ],
        remainder='drop'
    )
    
    return preprocessor
