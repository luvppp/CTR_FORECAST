import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import Dataset
import torch

class CTRDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = torch.LongTensor(X)
        self.y = torch.FloatTensor(y) if y is not None else None
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]

def process_time(df):
    # hour format: YYMMDDHH
    df['hour_str'] = df['hour'].astype(str)
    # Year, Month, Day, Hour
    # 14091123 -> 2014-09-11 23:00
    df['day'] = df['hour_str'].apply(lambda x: int(x[4:6]))
    df['hour_of_day'] = df['hour_str'].apply(lambda x: int(x[6:8]))
    
    # Create a datetime object to extract day of week
    df['dt'] = pd.to_datetime(df['hour_str'], format='%y%m%d%H')
    df['day_of_week'] = df['dt'].dt.dayofweek
    
    return df.drop(['hour', 'hour_str', 'dt'], axis=1)

def add_interaction_features(df):
    """
    Creates explicit feature interactions.
    """
    print("Feature Engineering: Creating interaction features...")
    # 1. Device IP + App ID (User context in App)
    df['user_app_interact'] = df['device_ip'].astype(str) + '_' + df['app_id'].astype(str)
    
    # 2. Device IP + Site ID (User context in Site)
    df['user_site_interact'] = df['device_ip'].astype(str) + '_' + df['site_id'].astype(str)
    
    # 3. Banner Pos + Site Category (Contextual)
    df['pos_site_cat_interact'] = df['banner_pos'].astype(str) + '_' + df['site_category'].astype(str)
    
    return df

def get_categorical_features(df):
    features = [col for col in df.columns if col not in ['id', 'click']]
    return features

class FrequencyEncoder:
    def __init__(self, min_freq=10):
        self.min_freq = min_freq
        self.vocab = {}
        self.unk_token = 0
        
    def fit(self, series):
        counts = series.value_counts()
        # Filter keep
        keep = counts[counts >= self.min_freq].index
        
        # Mapping: Value -> ID
        # Start IDs from 1, leave 0 for UNK
        self.vocab = {val: i+1 for i, val in enumerate(keep)}
        return self
        
    def transform(self, series):
        return series.map(lambda x: self.vocab.get(x, self.unk_token)).values

    def fit_transform(self, series):
        self.fit(series)
        return self.transform(series)
        
    def num_classes(self):
        return len(self.vocab) + 1 # +1 for UNK

def preprocess_data(train_df, test_df=None, min_freq=5):
    """
    Preprocesses data with frequency filtering for high cardinality features.
    Fits encoders on train_df only to save memory and ensure correct validation.
    """
    print("Feature Engineering: Extracting time features...")
    
    # Process time features separately to save memory
    train_df = process_time(train_df)
    train_df = add_interaction_features(train_df)
    
    if test_df is not None:
        test_df = process_time(test_df)
        test_df = add_interaction_features(test_df)
    
    features = get_categorical_features(train_df)
    feat_sizes = []
    
    print(f"Encoding features with min_freq={min_freq}...")
    
    encoders = {}
    
    for feat in features:
        # Determine if we should use frequency threshold
        if train_df[feat].nunique() > 1000:
            enc = FrequencyEncoder(min_freq=min_freq)
        else:
            enc = FrequencyEncoder(min_freq=1) # Keep all for small cats
            
        # Fit on TRAIN data only
        # Note: We convert to string to ensure consistency
        train_df[feat] = train_df[feat].astype(str)
        enc.fit(train_df[feat])
        train_df[feat] = enc.transform(train_df[feat])
        
        if test_df is not None:
             test_df[feat] = test_df[feat].astype(str)
             test_df[feat] = enc.transform(test_df[feat])
             
        feat_sizes.append(enc.num_classes())
        encoders[feat] = enc
        
    # Memory optimization
    print("Optimizing memory usage...")
    for col in train_df.columns:
        if train_df[col].dtype == 'int64' or train_df[col].dtype == 'int32':
            train_df[col] = pd.to_numeric(train_df[col], downcast='integer')
            
    if test_df is not None:
        for col in test_df.columns:
            if test_df[col].dtype == 'int64' or test_df[col].dtype == 'int32':
                test_df[col] = pd.to_numeric(test_df[col], downcast='integer')
                
    return train_df, test_df, feat_sizes, features

def generate_dummy_data(num_samples=1000):
    # Generate random features first
    data = {
        'id': np.arange(num_samples),
        'hour': [f"1409{np.random.randint(21, 30):02d}{np.random.randint(0, 24):02d}" for _ in range(num_samples)],
        'C1': np.random.randint(1000, 1010, num_samples),
        'banner_pos': np.random.randint(0, 2, num_samples),
        'site_id': np.random.randint(0, 100, num_samples),
        'site_domain': np.random.randint(0, 100, num_samples),
        'site_category': np.random.randint(0, 20, num_samples),
        'app_id': np.random.randint(0, 100, num_samples),
        'app_domain': np.random.randint(0, 50, num_samples),
        'app_category': np.random.randint(0, 10, num_samples),
        'device_id': np.random.randint(0, 1000, num_samples),
        'device_ip': np.random.randint(0, 1000, num_samples),
        'device_model': np.random.randint(0, 100, num_samples),
        'device_type': np.random.randint(0, 5, num_samples),
        'device_conn_type': np.random.randint(0, 5, num_samples),
    }
    # Add C14-C21
    for i in range(14, 22):
        data[f'C{i}'] = np.random.randint(0, 100, num_samples)
    
    df = pd.DataFrame(data)
    
    # Generate synthetic 'click' signal to allow model to learn (for demo purposes)
    logits = (df['C1'] - 1005) * 0.1 + \
             (df['banner_pos'] * 0.5) + \
             (df['device_type'] * 0.3) + \
             np.random.normal(0, 0.5, num_samples)
             
    df['click'] = (logits > 0).astype(int)
    
    return df
