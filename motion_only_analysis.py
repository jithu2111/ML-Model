import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("="*70)
print("PIN PREDICTION USING MOTION SENSORS ONLY (No Touch Coordinates)")
print("="*70)

# 1. Load Data
df = pd.read_parquet('/Users/jithu/Desktop/SenseKey_Data/1201/combined_data.parquet')

# Clean Data (Motion Only - No Cheating with touch coordinates!)
df = df.dropna(subset=['digit_pressed'])
df['digit_pressed'] = df['digit_pressed'].astype(int)

print(f"\nTotal rows: {len(df)}")
print(f"Unique digits: {sorted(df['digit_pressed'].unique())}")

# Create Segments (group by button press)
df['segment_id'] = (df['digit_position'] != df['digit_position'].shift()).cumsum()

# 2. Extract MOTION-ONLY Features (NO touch_x, touch_y)
motion_cols = [
    'accel_x', 'accel_y', 'accel_z', 'accel_magnitude',
    'gyro_x', 'gyro_y', 'gyro_z', 'gyro_magnitude',
    'rot_x', 'rot_y', 'rot_z', 'rot_scalar'
]

# Aggregate per segment (mean, std, max, min)
agg_ops = {col: ['mean', 'std', 'max', 'min'] for col in motion_cols if col in df.columns}
agg_ops['digit_pressed'] = 'first'

X_grouped = df.groupby('segment_id').agg(agg_ops)
X_grouped.columns = ['_'.join(col).strip() for col in X_grouped.columns.values]
X_grouped = X_grouped.rename(columns={'digit_pressed_first': 'label'})

# Filter valid digits
X_final = X_grouped[X_grouped['label'].isin([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])].copy()
y = X_final['label'].astype(int)
X = X_final.drop(columns=['label'])

# Handle missing values (NaN/Inf)
print(f"\nTotal samples (button presses): {len(X)}")
print(f"Number of features: {X.shape[1]}")
print(f"Missing values before cleaning: {X.isna().sum().sum()}")
print(f"Infinite values before cleaning: {np.isinf(X).sum().sum()}")

# Replace inf with NaN, then fill NaN with 0
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

print(f"Missing values after cleaning: {X.isna().sum().sum()}")
print(f"\nFeatures used:")
for i, col in enumerate(X.columns, 1):
    print(f"  {i}. {col}")

print(f"\nDigit distribution:")
print(y.value_counts().sort_index())

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {len(X_train)}")
print(f"Test size: {len(X_test)}")

# 4. Test Multiple Models
print("\n" + "="*70)
print("COMPARING DIFFERENT MODELS")
print("="*70)

models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'Neural Network (MLP)': MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=500, random_state=42),
    'SVM (RBF kernel)': SVC(kernel='rbf', random_state=42),
}

results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Evaluate
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print(f"  Test Accuracy: {acc:.2%}")

    # Cross-validation for more reliable estimate
    cv_scores = cross_val_score(model, X, y, cv=5, n_jobs=-1)
    print(f"  Cross-Val Accuracy (mean ± std): {cv_scores.mean():.2%} ± {cv_scores.std():.2%}")

# 5. Best Model - Detailed Analysis
print("\n" + "="*70)
print("DETAILED ANALYSIS - BEST MODEL")
print("="*70)

best_model_name = max(results, key=results.get)
best_model = models[best_model_name]
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print(f"\nBest Model: {best_model_name}")
print(f"Test Accuracy: {results[best_model_name]:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=range(10), yticklabels=range(10))
plt.title(f'Confusion Matrix - {best_model_name}\nMotion Sensors Only (No Touch Coordinates)')
plt.xlabel('Predicted Digit')
plt.ylabel('True Digit')
plt.tight_layout()
plt.savefig('confusion_matrix_motion_only.png')
print("\n✅ Confusion matrix saved as 'confusion_matrix_motion_only.png'")

# 6. Feature Importance (for Random Forest)
if best_model_name == 'Random Forest':
    print("\nTop 10 Most Important Features:")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(feature_importance.head(10).to_string(index=False))

    # Plot feature importance
    plt.figure(figsize=(12, 6))
    top_features = feature_importance.head(15)
    plt.barh(range(len(top_features)), top_features['importance'])
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance')
    plt.title('Top 15 Feature Importances - Random Forest')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance_motion_only.png')
    print("✅ Feature importance plot saved as 'feature_importance_motion_only.png'")

# 7. Summary
print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"\nUsing ONLY motion sensors (accelerometer, gyroscope, rotation):")
print(f"Best Model: {best_model_name}")
print(f"Accuracy: {results[best_model_name]:.2%}")
print(f"\nThis is the realistic accuracy for PIN prediction without knowing")
print(f"where the user touched on the screen (using motion patterns only).")
print("\nComparison:")
print(f"  - With touch coordinates: 99.86% ✓")
print(f"  - Without touch coordinates (motion only): {results[best_model_name]:.2%}")

# 8. Per-digit accuracy
print("\nPer-Digit Accuracy:")
for digit in range(10):
    mask = y_test == digit
    if mask.sum() > 0:
        digit_acc = accuracy_score(y_test[mask], y_pred[mask])
        print(f"  Digit {digit}: {digit_acc:.2%}")

# 9. Save Model
print("\n" + "="*70)
print("SAVING MODEL")
print("="*70)

import pickle

# Save the best model
model_filename = 'pkl files/random_forest_motion_only.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(best_model, f)
print(f"✅ Model saved as '{model_filename}'")

# Save feature names for reference
feature_names = X.columns.tolist()
with open('feature_names_motion_only.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print(f"✅ Feature names saved as 'feature_names_motion_only.pkl'")

print("\nTo load and use the model later:")
print("  with open('random_forest_motion_only.pkl', 'rb') as f:")
print("      model = pickle.load(f)")
print("  predictions = model.predict(X_new)")