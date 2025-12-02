import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

print("="*70)
print("PIN PREDICTION WITH TEMPORAL FEATURES")
print("Motion Sensors + Timing Patterns")
print("="*70)

# 1. Load Data
df = pd.read_parquet('/Users/jithu/Desktop/SenseKey_Data/1201/combined_data.parquet')

# Clean Data
df = df.dropna(subset=['digit_pressed'])
df['digit_pressed'] = df['digit_pressed'].astype(int)

print(f"\nTotal rows: {len(df)}")

# Create Segments (group by button press)
df['segment_id'] = (df['digit_position'] != df['digit_position'].shift()).cumsum()

# Sort by time to ensure temporal ordering
df = df.sort_values(['segment_id', 'timestamp_ms'])

print(f"Total segments (button presses): {df['segment_id'].nunique()}")

# 2. Extract ENHANCED Features (Motion + Temporal)
print("\n" + "="*70)
print("FEATURE EXTRACTION")
print("="*70)

motion_cols = [
    'accel_x', 'accel_y', 'accel_z', 'accel_magnitude',
    'gyro_x', 'gyro_y', 'gyro_z', 'gyro_magnitude',
    'rot_x', 'rot_y', 'rot_z', 'rot_scalar'
]

# Define aggregation operations for motion features
agg_ops = {}

# Motion features: mean, std, max, min
for col in motion_cols:
    if col in df.columns:
        agg_ops[col] = ['mean', 'std', 'max', 'min']

# Add temporal features to aggregation
agg_ops['time_from_start_ms'] = ['min', 'max', 'count']  # Duration and sample count
agg_ops['digit_pressed'] = 'first'
agg_ops['digit_position'] = 'first'

# Group by segment
X_grouped = df.groupby('segment_id').agg(agg_ops)
X_grouped.columns = ['_'.join(col).strip() for col in X_grouped.columns.values]
X_grouped = X_grouped.rename(columns={'digit_pressed_first': 'label', 'digit_position_first': 'position'})

# Calculate additional temporal features
print("\nCalculating temporal features...")

# 1. Button press duration (time spent on each button)
X_grouped['button_duration_ms'] = (
    X_grouped['time_from_start_ms_max'] - X_grouped['time_from_start_ms_min']
)

# 2. Sample rate (samples per millisecond - indicates motion intensity)
X_grouped['sample_rate'] = (
    X_grouped['time_from_start_ms_count'] / (X_grouped['button_duration_ms'] + 1)
)

# 3. Velocity features (change over time)
# We'll compute these per segment using the raw data
def compute_velocity_features(group):
    """Compute velocity (rate of change) for motion sensors"""
    if len(group) < 2:
        return pd.Series({
            'accel_velocity': 0,
            'gyro_velocity': 0,
            'rot_velocity': 0
        })

    # Sort by time
    group = group.sort_values('time_from_start_ms')

    # Time differences
    time_diff = group['time_from_start_ms'].diff().fillna(1)

    # Acceleration velocity (change in acceleration over time)
    accel_change = np.sqrt(
        group['accel_x'].diff()**2 +
        group['accel_y'].diff()**2 +
        group['accel_z'].diff()**2
    )
    accel_velocity = (accel_change / time_diff).mean()

    # Gyroscope velocity (change in rotation over time)
    gyro_change = np.sqrt(
        group['gyro_x'].diff()**2 +
        group['gyro_y'].diff()**2 +
        group['gyro_z'].diff()**2
    )
    gyro_velocity = (gyro_change / time_diff).mean()

    # Rotation vector velocity
    rot_change = np.sqrt(
        group['rot_x'].diff()**2 +
        group['rot_y'].diff()**2 +
        group['rot_z'].diff()**2
    )
    rot_velocity = (rot_change / time_diff).mean()

    return pd.Series({
        'accel_velocity': accel_velocity,
        'gyro_velocity': gyro_velocity,
        'rot_velocity': rot_velocity
    })

# Compute velocity features
velocity_features = df.groupby('segment_id').apply(compute_velocity_features)
X_grouped = X_grouped.join(velocity_features)

# 4. Inter-Keystroke Timing (IKT)
print("Calculating inter-keystroke timing...")

# Get first timestamp of each segment
segment_times = df.groupby('segment_id')['time_from_start_ms'].min()

# Calculate time difference between consecutive button presses
X_grouped['inter_keystroke_time'] = segment_times.diff()

# For the first press in a PIN, set to 0
X_grouped['inter_keystroke_time'] = X_grouped['inter_keystroke_time'].fillna(0)

# 5. Position-based features (where in the PIN sequence)
X_grouped['is_first_digit'] = (X_grouped['position'] == 0).astype(int)
X_grouped['is_last_digit'] = (X_grouped['position'] == 3).astype(int)

# Filter valid digits
X_final = X_grouped[X_grouped['label'].isin([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])].copy()
y = X_final['label'].astype(int)
X = X_final.drop(columns=['label', 'position'])

# Handle missing values
print(f"\nTotal samples: {len(X)}")
print(f"Number of features: {X.shape[1]}")
print(f"Missing values before cleaning: {X.isna().sum().sum()}")
print(f"Infinite values before cleaning: {np.isinf(X).sum().sum()}")

X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

print(f"Missing values after cleaning: {X.isna().sum().sum()}")

# Print feature categories
print("\n" + "="*70)
print("FEATURE SUMMARY")
print("="*70)

motion_features = [col for col in X.columns if any(m in col for m in motion_cols)]
temporal_features = [col for col in X.columns if any(t in col for t in
    ['duration', 'sample_rate', 'velocity', 'inter_keystroke', 'is_first', 'is_last', 'time_from_start'])]

print(f"\nMotion features: {len(motion_features)}")
print(f"Temporal features: {len(temporal_features)}")
print(f"Total features: {len(X.columns)}")

print(f"\nTemporal features added:")
for feat in temporal_features:
    print(f"  - {feat}")

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {len(X_train)}")
print(f"Test size: {len(X_test)}")
print(f"\nDigit distribution:")
print(y.value_counts().sort_index())

# 4. Compare Models
print("\n" + "="*70)
print("MODEL COMPARISON")
print("="*70)

models = {
    'Random Forest (100 trees)': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Random Forest (200 trees)': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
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

    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, n_jobs=-1)
    print(f"  Cross-Val Accuracy: {cv_scores.mean():.2%} ± {cv_scores.std():.2%}")

# 5. Best Model Analysis
print("\n" + "="*70)
print("BEST MODEL ANALYSIS")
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
plt.title(f'Confusion Matrix - {best_model_name}\nMotion + Temporal Features')
plt.xlabel('Predicted Digit')
plt.ylabel('True Digit')
plt.tight_layout()
plt.savefig('confusion_matrix_with_temporal.png')
print("\n✅ Confusion matrix saved as 'confusion_matrix_with_temporal.png'")

# Feature Importance
if 'Random Forest' in best_model_name:
    print("\nTop 20 Most Important Features:")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': best_model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(feature_importance.head(20).to_string(index=False))

    # Separate temporal vs motion importance
    temporal_importance = feature_importance[
        feature_importance['feature'].isin(temporal_features)
    ]['importance'].sum()
    motion_importance = feature_importance[
        feature_importance['feature'].isin(motion_features)
    ]['importance'].sum()

    print(f"\n" + "="*70)
    print("FEATURE IMPORTANCE BREAKDOWN")
    print("="*70)
    print(f"Temporal features contribution: {temporal_importance:.2%}")
    print(f"Motion features contribution: {motion_importance:.2%}")

    # Plot feature importance
    plt.figure(figsize=(14, 8))
    top_features = feature_importance.head(20)
    colors = ['red' if feat in temporal_features else 'blue' for feat in top_features['feature']]
    plt.barh(range(len(top_features)), top_features['importance'], color=colors)
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel('Importance')
    plt.title('Top 20 Feature Importances\n(Red = Temporal, Blue = Motion)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('feature_importance_with_temporal.png')
    print("✅ Feature importance plot saved as 'feature_importance_with_temporal.png'")

# 6. Comparison with baseline
print("\n" + "="*70)
print("ACCURACY COMPARISON")
print("="*70)

print("\nBaseline (Motion Only):           ~31%")
print(f"Enhanced (Motion + Temporal):     {results[best_model_name]:.2%}")
print(f"Improvement:                      +{results[best_model_name] - 0.31:.2%}")

# Per-digit accuracy
print("\n" + "="*70)
print("PER-DIGIT ACCURACY")
print("="*70)

for digit in range(10):
    mask = y_test == digit
    if mask.sum() > 0:
        digit_acc = accuracy_score(y_test[mask], y_pred[mask])
        print(f"Digit {digit}: {digit_acc:.2%} ({mask.sum()} samples)")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"\n✅ Best accuracy with temporal features: {results[best_model_name]:.2%}")
print(f"   Previous (motion only): 30.95%")
print(f"   Improvement: +{(results[best_model_name] - 0.3095) * 100:.2f} percentage points")
print("\nKey temporal features:")
print("  - Button press duration")
print("  - Inter-keystroke timing (time between presses)")
print("  - Motion velocity (rate of change)")
print("  - Sample rate (motion intensity)")
print("  - Position in PIN sequence")

# 7. Save Model
print("\n" + "="*70)
print("SAVING MODEL")
print("="*70)

import pickle

# Save the best model
model_filename = 'random_forest_temporal.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(best_model, f)
print(f"✅ Model saved as '{model_filename}'")

# Save feature names for reference
feature_names = X.columns.tolist()
with open('feature_names_temporal.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print(f"✅ Feature names saved as 'feature_names_temporal.pkl'")

# Save temporal feature list specifically
temporal_feature_list = temporal_features
with open('temporal_feature_list.pkl', 'wb') as f:
    pickle.dump(temporal_feature_list, f)
print(f"✅ Temporal feature list saved as 'temporal_feature_list.pkl'")

print("\nSaved files:")
print("  - random_forest_temporal.pkl (trained model)")
print("  - feature_names_temporal.pkl (all 59 feature names)")
print("  - temporal_feature_list.pkl (11 temporal feature names)")

print("\nTo load and use the model later:")
print("  with open('random_forest_temporal.pkl', 'rb') as f:")
print("      model = pickle.load(f)")
print("  predictions = model.predict(X_new)")