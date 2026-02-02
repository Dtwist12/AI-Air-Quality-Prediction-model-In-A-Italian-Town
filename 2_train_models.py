import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
import pickle


def load_preprocessed_data(data_dir='preprocessed_data'):
    print("="*70)
    print("LOADING PREPROCESSED DATA")
    print("="*70)
    
    X_train = np.load(f'{data_dir}/X_train.npy', allow_pickle=True)
    X_test = np.load(f'{data_dir}/X_test.npy', allow_pickle=True)
    y_train = np.load(f'{data_dir}/y_train.npy', allow_pickle=True)
    y_test = np.load(f'{data_dir}/y_test.npy', allow_pickle=True)
    X_train_scaled = np.load(f'{data_dir}/X_train_scaled.npy', allow_pickle=True)
    X_test_scaled = np.load(f'{data_dir}/X_test_scaled.npy', allow_pickle=True)
    
    print(f" Data loaded successfully")
    print(f"  - Training samples: {X_train.shape[0]}")
    print(f"  - Testing samples: {X_test.shape[0]}")
    print(f"  - Features: {X_train.shape[1]}")
    
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled


def train_baseline_model(y_train):
    print("\n" + "="*70)
    print("MODEL 1: BASELINE (MEAN PREDICTOR)")
    print("="*70)
    
    baseline_mean = y_train.mean()
    
    print(f" Baseline model created")
    print(f"  - Strategy: Always predict training set mean")
    print(f"  - Baseline prediction: {baseline_mean:.3f} mg/m³")
    
    return baseline_mean


def train_linear_regression(X_train_scaled, y_train):
    print("\n" + "="*70)
    print("MODEL 2: LINEAR REGRESSION")
    print("="*70)
    
    print("Training Linear Regression model...")
    lr_model = LinearRegression()
    lr_model.fit(X_train_scaled, y_train)
    
    print(f" Model trained successfully")
    print(f"  - Algorithm: Ordinary Least Squares (OLS)")
    print(f"  - Features used: {X_train_scaled.shape[1]}")
    print(f"  - Training samples: {X_train_scaled.shape[0]}")
    print(f"  - Intercept: {lr_model.intercept_:.3f}")
    print(f"  - Number of coefficients: {len(lr_model.coef_)}")
    
    feature_names = ['PT08.S1(CO)', 'C6H6(GT)', 'PT08.S2(NMHC)', 'NOx(GT)', 
                     'PT08.S3(NOx)', 'NO2(GT)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 
                     'T', 'RH', 'AH']
    
    coef_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': lr_model.coef_
    }).sort_values('Coefficient', key=abs, ascending=False)
    
    print(f"\n  Top 3 features by coefficient magnitude:")
    for idx, row in coef_df.head(3).iterrows():
        print(f"    - {row['Feature']}: {row['Coefficient']:.4f}")
    
    return lr_model


def train_decision_tree(X_train, y_train, max_depth=10, random_state=42):
    print("\n" + "="*70)
    print("MODEL 3: DECISION TREE REGRESSOR")
    print("="*70)
    
    print(f"Training Decision Tree model (max_depth={max_depth})...")
    dt_model = DecisionTreeRegressor(max_depth=max_depth, random_state=random_state)
    dt_model.fit(X_train, y_train)
    
    print(f" Model trained successfully")
    print(f"  - Algorithm: CART (Classification and Regression Trees)")
    print(f"  - Max depth: {max_depth}")
    print(f"  - Actual tree depth: {dt_model.get_depth()}")
    print(f"  - Number of leaves: {dt_model.get_n_leaves()}")
    print(f"  - Features used: {X_train.shape[1]}")
    print(f"  - Training samples: {X_train.shape[0]}")
    
    feature_names = ['PT08.S1(CO)', 'C6H6(GT)', 'PT08.S2(NMHC)', 'NOx(GT)', 
                     'PT08.S3(NOx)', 'NO2(GT)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 
                     'T', 'RH', 'AH']
    
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': dt_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    print(f"\n  Top 3 features by importance:")
    for idx, row in importance_df.head(3).iterrows():
        print(f"    - {row['Feature']}: {row['Importance']:.4f}")
    
    return dt_model


def save_models(baseline_mean, lr_model, dt_model, output_dir='trained_models'):
    import os
    
    print("\n" + "="*70)
    print("SAVING TRAINED MODELS")
    print("="*70)
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    with open(f'{output_dir}/baseline_model.pkl', 'wb') as f:
        pickle.dump({'mean': baseline_mean}, f)
    
    with open(f'{output_dir}/linear_regression_model.pkl', 'wb') as f:
        pickle.dump(lr_model, f)
    
    with open(f'{output_dir}/decision_tree_model.pkl', 'wb') as f:
        pickle.dump(dt_model, f)
    
    print(f" Models saved to '{output_dir}/' directory")
    print(f"  - baseline_model.pkl")
    print(f"  - linear_regression_model.pkl")
    print(f"  - decision_tree_model.pkl")


def main():
    print("\n" + "="*70)
    print("AIR QUALITY DATA - MODEL TRAINING PIPELINE")
    print("="*70)
    
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = load_preprocessed_data()
    
    print("\n" + "="*70)
    print("TRAINING MODELS")
    print("="*70)
    
    baseline_mean = train_baseline_model(y_train)
    
    lr_model = train_linear_regression(X_train_scaled, y_train)
    
    dt_model = train_decision_tree(X_train, y_train)
    
    save_models(baseline_mean, lr_model, dt_model)
    
    print("\n" + "="*70)
    print(" MODEL TRAINING COMPLETE!")
    print("="*70)
    print(f"\nAll models trained and saved successfully.")
    print(f"Models ready for evaluation.")
    print("="*70 + "\n")
    
    return baseline_mean, lr_model, dt_model


if __name__ == "__main__":
    baseline_mean, lr_model, dt_model = main()
