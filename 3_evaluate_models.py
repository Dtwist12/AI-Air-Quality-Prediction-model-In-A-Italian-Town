import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle


def load_models(model_dir='trained_models'):
    print("="*70)
    print("LOADING TRAINED MODELS")
    print("="*70)
    
    with open(f'{model_dir}/baseline_model.pkl', 'rb') as f:
        baseline_data = pickle.load(f)
        baseline_mean = baseline_data['mean']
    
    with open(f'{model_dir}/linear_regression_model.pkl', 'rb') as f:
        lr_model = pickle.load(f)
    
    with open(f'{model_dir}/decision_tree_model.pkl', 'rb') as f:
        dt_model = pickle.load(f)
    
    print(f"✓ Models loaded successfully")
    print(f"  - Baseline (Mean Predictor)")
    print(f"  - Linear Regression")
    print(f"  - Decision Tree Regressor")
    
    return baseline_mean, lr_model, dt_model


def load_test_data(data_dir='preprocessed_data'):
    print("\n" + "="*70)
    print("LOADING TEST DATA")
    print("="*70)
    
    X_test = np.load(f'{data_dir}/X_test.npy', allow_pickle=True)
    y_test = np.load(f'{data_dir}/y_test.npy', allow_pickle=True)
    X_test_scaled = np.load(f'{data_dir}/X_test_scaled.npy', allow_pickle=True)
    
    print(f"✓ Test data loaded")
    print(f"  - Test samples: {X_test.shape[0]}")
    print(f"  - Features: {X_test.shape[1]}")
    
    return X_test, y_test, X_test_scaled


def evaluate_baseline(baseline_mean, y_test):
    print("\n" + "="*70)
    print("EVALUATING MODEL 1: BASELINE")
    print("="*70)
    
    baseline_predictions = np.full(len(y_test), baseline_mean)
    
    mae = mean_absolute_error(y_test, baseline_predictions)
    rmse = np.sqrt(mean_squared_error(y_test, baseline_predictions))
    r2 = r2_score(y_test, baseline_predictions)
    
    print(f"Baseline Performance:")
    print(f"  - Mean Absolute Error (MAE): {mae:.3f} mg/m³")
    print(f"  - Root Mean Squared Error (RMSE): {rmse:.3f} mg/m³")
    print(f"  - R² Score: {r2:.3f}")
    
    return {
        'name': 'Baseline (Mean)',
        'predictions': baseline_predictions,
        'mae': mae,
        'rmse': rmse,
        'r2': r2
    }


def evaluate_linear_regression(lr_model, X_test_scaled, y_test):
    print("\n" + "="*70)
    print("EVALUATING MODEL 2: LINEAR REGRESSION")
    print("="*70)
    
    lr_predictions = lr_model.predict(X_test_scaled)
    
    mae = mean_absolute_error(y_test, lr_predictions)
    rmse = np.sqrt(mean_squared_error(y_test, lr_predictions))
    r2 = r2_score(y_test, lr_predictions)
    
    print(f"Linear Regression Performance:")
    print(f"  - Mean Absolute Error (MAE): {mae:.3f} mg/m³")
    print(f"  - Root Mean Squared Error (RMSE): {rmse:.3f} mg/m³")
    print(f"  - R² Score: {r2:.3f}")
    
    return {
        'name': 'Linear Regression',
        'predictions': lr_predictions,
        'mae': mae,
        'rmse': rmse,
        'r2': r2
    }


def evaluate_decision_tree(dt_model, X_test, y_test):
    print("\n" + "="*70)
    print("EVALUATING MODEL 3: DECISION TREE")
    print("="*70)
    
    dt_predictions = dt_model.predict(X_test)
    
    mae = mean_absolute_error(y_test, dt_predictions)
    rmse = np.sqrt(mean_squared_error(y_test, dt_predictions))
    r2 = r2_score(y_test, dt_predictions)
    
    print(f"Decision Tree Performance:")
    print(f"  - Mean Absolute Error (MAE): {mae:.3f} mg/m³")
    print(f"  - Root Mean Squared Error (RMSE): {rmse:.3f} mg/m³")
    print(f"  - R² Score: {r2:.3f}")
    
    return {
        'name': 'Decision Tree',
        'predictions': dt_predictions,
        'mae': mae,
        'rmse': rmse,
        'r2': r2
    }


def compare_models(results_list, baseline_mae):
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    
    comparison_df = pd.DataFrame([
        {
            'Model': result['name'],
            'MAE': result['mae'],
            'RMSE': result['rmse'],
            'R² Score': result['r2']
        }
        for result in results_list
    ])
    
    print(comparison_df.to_string(index=False))
    print("="*70)
    
    best_model_idx = comparison_df['R² Score'].idxmax()
    best_model = comparison_df.iloc[best_model_idx]
    
    print(f"\nBEST MODEL: {best_model['Model']}")
    print(f"  - MAE: {best_model['MAE']:.3f} mg/m³")
    print(f"  - RMSE: {best_model['RMSE']:.3f} mg/m³")
    print(f"  - R² Score: {best_model['R² Score']:.3f}")
    
    if best_model['Model'] != 'Baseline (Mean)':
        improvement = ((baseline_mae - best_model['MAE']) / baseline_mae * 100)
        print(f"  - Improvement over baseline: {improvement:.1f}%")
    
    return comparison_df


def create_comparison_plots(results_list, y_test, save_plots=True):
    print("\n" + "="*70)
    print("GENERATING VISUALIZATIONS")
    print("="*70)
    
    sns.set_style('whitegrid')
    
    ml_results = [r for r in results_list if r['name'] != 'Baseline (Mean)']
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    for idx, result in enumerate(ml_results):
        ax = axes[idx]
        predictions = result['predictions']
        
        ax.scatter(y_test, predictions, alpha=0.5, s=20)
        
        ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                'r--', lw=2, label='Perfect Prediction')
        
        ax.set_xlabel('Actual CO (mg/m³)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted CO (mg/m³)', fontsize=12, fontweight='bold')
        ax.set_title(f"{result['name']}\nR² = {result['r2']:.3f}, MAE = {result['mae']:.3f}", 
                     fontsize=13, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('model_predictions_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: model_predictions_comparison.png")
    
    plt.show()
    
    comparison_df = pd.DataFrame([
        {'Model': r['name'], 'MAE': r['mae'], 'RMSE': r['rmse'], 'R² Score': r['r2']}
        for r in results_list
    ])
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metrics = ['MAE', 'RMSE', 'R² Score']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    for idx, metric in enumerate(metrics):
        axes[idx].bar(comparison_df['Model'], comparison_df[metric], 
                     color=colors[idx], alpha=0.8, edgecolor='black')
        axes[idx].set_ylabel(metric, fontsize=12, fontweight='bold')
        axes[idx].set_title(f'{metric} Comparison', fontsize=13, fontweight='bold')
        axes[idx].tick_params(axis='x', rotation=15)
        axes[idx].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(comparison_df[metric]):
            axes[idx].text(i, v + 0.02, f'{v:.3f}', ha='center', 
                          fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    if save_plots:
        plt.savefig('metrics_comparison.png', dpi=300, bbox_inches='tight')
        print("✓ Saved: metrics_comparison.png")
    
    plt.show()


def save_evaluation_results(results_list, comparison_df, output_file='evaluation_results.txt'):
    print("\n" + "="*70)
    print("SAVING EVALUATION RESULTS")
    print("="*70)
    
    with open(output_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("AIR QUALITY PREDICTION - MODEL EVALUATION RESULTS\n")
        f.write("="*70 + "\n\n")
        
        f.write("MODEL COMPARISON TABLE\n")
        f.write("-"*70 + "\n")
        f.write(comparison_df.to_string(index=False))
        f.write("\n" + "-"*70 + "\n\n")
        
        best_idx = comparison_df['R² Score'].idxmax()
        best_model = comparison_df.iloc[best_idx]
        
        f.write("BEST MODEL\n")
        f.write("-"*70 + "\n")
        f.write(f"Model: {best_model['Model']}\n")
        f.write(f"MAE: {best_model['MAE']:.3f} mg/m³\n")
        f.write(f"RMSE: {best_model['RMSE']:.3f} mg/m³\n")
        f.write(f"R² Score: {best_model['R² Score']:.3f}\n")
        f.write("-"*70 + "\n")
    
    print(f"✓ Results saved to: {output_file}")


def main():
    print("\n" + "="*70)
    print("AIR QUALITY DATA - MODEL EVALUATION PIPELINE")
    print("="*70)
    
    baseline_mean, lr_model, dt_model = load_models()
    
    X_test, y_test, X_test_scaled = load_test_data()
    
    results_list = []
    
    baseline_results = evaluate_baseline(baseline_mean, y_test)
    results_list.append(baseline_results)
    
    lr_results = evaluate_linear_regression(lr_model, X_test_scaled, y_test)
    results_list.append(lr_results)
    
    dt_results = evaluate_decision_tree(dt_model, X_test, y_test)
    results_list.append(dt_results)
    
    comparison_df = compare_models(results_list, baseline_results['mae'])
    
    create_comparison_plots(results_list, y_test, save_plots=True)
    
    save_evaluation_results(results_list, comparison_df)
    
    print("\n" + "="*70)
    print("✓ MODEL EVALUATION COMPLETE!")
    print("="*70)
    print(f"\nAll models evaluated successfully.")
    print(f"Results saved and visualizations generated.")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
