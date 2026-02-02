import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath='AirQualityUCI.csv'):
    print("="*70)
    print("STEP 1: LOADING DATA")
    print("="*70)
    
    df = pd.read_csv(filepath, sep=';', decimal=',')
    
    print(f"✓ Dataset loaded successfully")
    print(f"  - Shape: {df.shape}")
    print(f"  - Columns: {df.shape[1]}")
    print(f"  - Rows: {df.shape[0]}")
    
    return df


def clean_data(df):
    print("\n" + "="*70)
    print("STEP 2: DATA CLEANING")
    print("="*70)
    
    df = df.iloc[:, :-2]
    print(f"✓ Removed empty columns")
    
    df = df.replace(-200, np.nan)
    print(f"✓ Replaced -200 with NaN")
    
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H.%M.%S')
    df = df.drop(['Date', 'Time'], axis=1)
    print(f"✓ Combined Date and Time into DateTime")
    
    df_clean = df[df['CO(GT)'].notna()].copy()
    print(f"✓ Removed rows with missing CO(GT): {len(df) - len(df_clean)} rows")
    
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
    
    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col].fillna(df_clean[col].median(), inplace=True)
    
    print(f"✓ Applied median imputation for remaining missing values")
    print(f"  Final dataset shape: {df_clean.shape}")
    
    return df_clean


def select_features(df_clean):
    print("\n" + "="*70)
    print("STEP 3: FEATURE SELECTION")
    print("="*70)
    
    feature_cols = ['PT08.S1(CO)', 'C6H6(GT)', 'PT08.S2(NMHC)', 'NOx(GT)', 
                    'PT08.S3(NOx)', 'NO2(GT)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 
                    'T', 'RH', 'AH']
    
    X = df_clean[feature_cols]
    y = df_clean['CO(GT)']
    
    print(f"✓ Selected {len(feature_cols)} features")
    print(f"  Features shape: {X.shape}")
    print(f"  Target shape: {y.shape}")
    
    correlation_with_target = df_clean[['CO(GT)'] + feature_cols].corr()['CO(GT)'].drop('CO(GT)')
    top_features = correlation_with_target.abs().sort_values(ascending=False).head(5)
    
    print(f"\n  Top 5 features by correlation with CO(GT):")
    for feature, corr in top_features.items():
        print(f"    - {feature}: {corr:.3f}")
    
    return X, y


def split_and_scale_data(X, y, test_size=0.2, random_state=42):
    print("\n" + "="*70)
    print("STEP 4: TRAIN-TEST SPLIT AND SCALING")
    print("="*70)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    print(f"✓ Data split complete")
    print(f"  - Training samples: {X_train.shape[0]} ({(1-test_size)*100:.0f}%)")
    print(f"  - Testing samples: {X_test.shape[0]} ({test_size*100:.0f}%)")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"✓ Feature scaling applied (StandardScaler)")
    print(f"  - Mean: 0, Standard Deviation: 1")
    
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled


def save_preprocessed_data(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, output_dir='preprocessed_data'):
    import os
    
    print("\n" + "="*70)
    print("STEP 5: SAVING PREPROCESSED DATA")
    print("="*70)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    np.save(f'{output_dir}/X_train.npy', X_train.values)
    np.save(f'{output_dir}/X_test.npy', X_test.values)
    np.save(f'{output_dir}/y_train.npy', y_train.values)
    np.save(f'{output_dir}/y_test.npy', y_test.values)
    np.save(f'{output_dir}/X_train_scaled.npy', X_train_scaled)
    np.save(f'{output_dir}/X_test_scaled.npy', X_test_scaled)
    
    print(f"✓ Preprocessed data saved to '{output_dir}/' directory")
    print(f"  - X_train.npy, X_test.npy")
    print(f"  - y_train.npy, y_test.npy")
    print(f"  - X_train_scaled.npy, X_test_scaled.npy")


def main():
    print("\n" + "="*70)
    print("AIR QUALITY DATA - PREPROCESSING PIPELINE")
    print("="*70)
    
    df = load_data()
    
    df_clean = clean_data(df)
    
    X, y = select_features(df_clean)
    
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = split_and_scale_data(X, y)
    
    save_preprocessed_data(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled)
    
    print("\n" + "="*70)
    print("✓ PREPROCESSING COMPLETE!")
    print("="*70)
    print(f"\nData is ready for model training.")
    print(f"Run '2_train_models.py' to train machine learning models.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
