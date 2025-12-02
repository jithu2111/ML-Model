import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (LSTM, Dense, Dropout, Bidirectional,
                                      BatchNormalization, Input, Concatenate)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

print("="*70)
print("HYBRID LSTM + TEMPORAL FEATURES MODEL")
print("Sequential Motion Patterns + Inter-Keystroke Timing")
print("="*70)

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

# 1. Load Data
print("\nLoading data...")
df = pd.read_parquet('/Users/jithu/Desktop/SenseKey_Data/1201/combined_data.parquet')

df = df.dropna(subset=['digit_pressed'])
df['digit_pressed'] = df['digit_pressed'].astype(int)

print(f"Total rows: {len(df)}")

# Create Segments
df['segment_id'] = (df['digit_position'] != df['digit_position'].shift()).cumsum()
df = df.sort_values(['segment_id', 'timestamp_ms'])

print(f"Total segments: {df['segment_id'].nunique()}")

# 2. Extract Sequential Features (for LSTM)
print("\n" + "="*70)
print("PART 1: SEQUENTIAL FEATURES (LSTM)")
print("="*70)

sequence_features = [
    'accel_x', 'accel_y', 'accel_z', 'accel_magnitude',
    'gyro_x', 'gyro_y', 'gyro_z', 'gyro_magnitude',
    'rot_x', 'rot_y', 'rot_z', 'rot_scalar'
]

sequence_features = [f for f in sequence_features if f in df.columns]
print(f"Sequential features: {len(sequence_features)}")

# 3. Extract Temporal Features (for Dense layer)
print("\n" + "="*70)
print("PART 2: TEMPORAL FEATURES (Dense)")
print("="*70)

# Compute temporal features per segment
def compute_temporal_features(group):
    """Compute all temporal features for a segment"""
    if len(group) < 2:
        return pd.Series({
            'button_duration_ms': 0,
            'sample_count': len(group),
            'sample_rate': 0,
            'accel_velocity': 0,
            'gyro_velocity': 0,
            'rot_velocity': 0
        })

    group = group.sort_values('time_from_start_ms')

    # Duration
    duration = group['time_from_start_ms'].max() - group['time_from_start_ms'].min()
    sample_count = len(group)
    sample_rate = sample_count / (duration + 1)

    # Velocities (rate of change)
    time_diff = group['time_from_start_ms'].diff().fillna(1)

    accel_change = np.sqrt(
        group['accel_x'].diff()**2 +
        group['accel_y'].diff()**2 +
        group['accel_z'].diff()**2
    )
    accel_velocity = (accel_change / time_diff).mean()

    gyro_change = np.sqrt(
        group['gyro_x'].diff()**2 +
        group['gyro_y'].diff()**2 +
        group['gyro_z'].diff()**2
    )
    gyro_velocity = (gyro_change / time_diff).mean()

    rot_change = np.sqrt(
        group['rot_x'].diff()**2 +
        group['rot_y'].diff()**2 +
        group['rot_z'].diff()**2
    )
    rot_velocity = (rot_change / time_diff).mean()

    return pd.Series({
        'button_duration_ms': duration,
        'sample_count': sample_count,
        'sample_rate': sample_rate,
        'accel_velocity': accel_velocity,
        'gyro_velocity': gyro_velocity,
        'rot_velocity': rot_velocity
    })

# Get temporal features
temporal_features_df = df.groupby('segment_id').apply(compute_temporal_features).reset_index()

# Get segment metadata
segment_metadata = df.groupby('segment_id').agg({
    'digit_pressed': 'first',
    'digit_position': 'first',
    'time_from_start_ms': 'min'
}).reset_index()

segment_metadata.columns = ['segment_id', 'label', 'position', 'start_time']

# Merge
temporal_features_df = temporal_features_df.merge(segment_metadata, on='segment_id')

# Calculate Inter-Keystroke Time (IKT) - THE MOST IMPORTANT FEATURE!
temporal_features_df['inter_keystroke_time'] = temporal_features_df['start_time'].diff()
temporal_features_df['inter_keystroke_time'] = temporal_features_df['inter_keystroke_time'].fillna(0)

# Position features
temporal_features_df['is_first_digit'] = (temporal_features_df['position'] == 0).astype(int)
temporal_features_df['is_last_digit'] = (temporal_features_df['position'] == 3).astype(int)

# List of temporal feature names
temporal_feature_names = [
    'button_duration_ms', 'sample_count', 'sample_rate',
    'accel_velocity', 'gyro_velocity', 'rot_velocity',
    'inter_keystroke_time', 'is_first_digit', 'is_last_digit'
]

print(f"Temporal features: {len(temporal_feature_names)}")
for feat in temporal_feature_names:
    print(f"  - {feat}")

# 4. Create Sequences (for LSTM)
print("\n" + "="*70)
print("CREATING HYBRID DATA STRUCTURE")
print("="*70)

SEQUENCE_LENGTH = 50

sequences = []
temporal_data = []
labels = []

for segment_id, group in df.groupby('segment_id'):
    label = group['digit_pressed'].iloc[0]

    if label not in range(10):
        continue

    # Sequential data
    group = group.sort_values('time_from_start_ms')
    sequence = group[sequence_features].values

    # Pad or truncate
    if len(sequence) < SEQUENCE_LENGTH:
        padding = np.zeros((SEQUENCE_LENGTH - len(sequence), len(sequence_features)))
        sequence = np.vstack([padding, sequence])
    else:
        sequence = sequence[-SEQUENCE_LENGTH:]

    # Temporal features for this segment
    temporal_row = temporal_features_df[temporal_features_df['segment_id'] == segment_id]
    if len(temporal_row) > 0:
        temporal_vector = temporal_row[temporal_feature_names].values[0]
    else:
        temporal_vector = np.zeros(len(temporal_feature_names))

    sequences.append(sequence)
    temporal_data.append(temporal_vector)
    labels.append(label)

sequences = np.array(sequences)
temporal_data = np.array(temporal_data)
labels = np.array(labels)

print(f"\nTotal samples: {len(sequences)}")
print(f"Sequential data shape: {sequences.shape}")
print(f"  - Time steps: {sequences.shape[1]}")
print(f"  - Features per step: {sequences.shape[2]}")
print(f"Temporal data shape: {temporal_data.shape}")
print(f"  - Temporal features: {temporal_data.shape[1]}")

# Clean data
sequences = np.nan_to_num(sequences, nan=0.0, posinf=0.0, neginf=0.0)
temporal_data = np.nan_to_num(temporal_data, nan=0.0, posinf=0.0, neginf=0.0)

# 5. Normalize
print("\n" + "="*70)
print("NORMALIZATION")
print("="*70)

# Normalize sequential data
original_shape = sequences.shape
sequences_reshaped = sequences.reshape(-1, sequences.shape[-1])
scaler_seq = StandardScaler()
sequences_normalized = scaler_seq.fit_transform(sequences_reshaped)
sequences = sequences_normalized.reshape(original_shape)

# Normalize temporal data
scaler_temporal = StandardScaler()
temporal_data = scaler_temporal.fit_transform(temporal_data)

print("Both feature types normalized")

# 6. Split Data
X_seq_train, X_seq_test, X_temp_train, X_temp_test, y_train, y_test = train_test_split(
    sequences, temporal_data, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"\nTrain samples: {len(X_seq_train)}")
print(f"Test samples: {len(X_seq_test)}")

y_train_cat = to_categorical(y_train, num_classes=10)
y_test_cat = to_categorical(y_test, num_classes=10)

# 7. Build Hybrid Model
print("\n" + "="*70)
print("BUILDING HYBRID MODEL")
print("="*70)

# Input for sequential data (LSTM branch)
input_seq = Input(shape=(SEQUENCE_LENGTH, len(sequence_features)), name='sequential_input')

# LSTM branch
lstm_out = Bidirectional(LSTM(128, return_sequences=True))(input_seq)
lstm_out = Dropout(0.3)(lstm_out)
lstm_out = Bidirectional(LSTM(64, return_sequences=True))(lstm_out)
lstm_out = Dropout(0.3)(lstm_out)
lstm_out = LSTM(32)(lstm_out)
lstm_out = Dropout(0.3)(lstm_out)

# Input for temporal features (Dense branch)
input_temporal = Input(shape=(len(temporal_feature_names),), name='temporal_input')

# Dense branch for temporal features
temporal_out = Dense(32, activation='relu')(input_temporal)
temporal_out = BatchNormalization()(temporal_out)
temporal_out = Dropout(0.3)(temporal_out)
temporal_out = Dense(16, activation='relu')(temporal_out)
temporal_out = Dropout(0.2)(temporal_out)

# Concatenate both branches
merged = Concatenate()([lstm_out, temporal_out])

# Final layers
x = Dense(64, activation='relu')(merged)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
x = Dense(32, activation='relu')(x)
x = Dropout(0.2)(x)

# Output
output = Dense(10, activation='softmax', name='output')(x)

# Create model
model = Model(inputs=[input_seq, input_temporal], outputs=output)

# Compile
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# 8. Train
print("\n" + "="*70)
print("TRAINING HYBRID MODEL")
print("="*70)

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=0.00001,
    verbose=1
)

history = model.fit(
    [X_seq_train, X_temp_train], y_train_cat,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# 9. Evaluate
print("\n" + "="*70)
print("EVALUATION")
print("="*70)

y_pred_probs = model.predict([X_seq_test, X_temp_test])
y_pred = np.argmax(y_pred_probs, axis=1)

test_acc = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {test_acc:.2%}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 10. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=range(10), yticklabels=range(10))
plt.title(f'Hybrid LSTM + Temporal - Confusion Matrix\nAccuracy: {test_acc:.2%}')
plt.xlabel('Predicted Digit')
plt.ylabel('True Digit')
plt.tight_layout()
plt.savefig('confusion_matrix_hybrid.png')
print("\n✅ Confusion matrix saved as 'confusion_matrix_hybrid.png'")

# 11. Training History
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['accuracy'], label='Train Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[0].set_title('Hybrid Model Accuracy')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

axes[1].plot(history.history['loss'], label='Train Loss')
axes[1].plot(history.history['val_loss'], label='Validation Loss')
axes[1].set_title('Hybrid Model Loss')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('hybrid_training_history.png')
print("✅ Training history saved as 'hybrid_training_history.png'")

# 12. Per-Digit Accuracy
print("\n" + "="*70)
print("PER-DIGIT ACCURACY")
print("="*70)

for digit in range(10):
    mask = y_test == digit
    if mask.sum() > 0:
        digit_acc = accuracy_score(y_test[mask], y_pred[mask])
        print(f"Digit {digit}: {digit_acc:.2%} ({mask.sum()} samples)")

# 13. Full Comparison
print("\n" + "="*70)
print("MODEL EVOLUTION - COMPLETE COMPARISON")
print("="*70)

print("\n1. Random Forest (Motion only):           30.95%")
print("2. Random Forest (Motion + Temporal):     35.24%")
print("3. LSTM (Sequential motion):              ~37-39%")
print(f"4. Hybrid LSTM + Temporal:                {test_acc:.2%}  ⭐")

print(f"\n✅ Total improvement from baseline:        +{(test_acc - 0.3095) * 100:.2f} pp")
print(f"✅ Improvement from best RF:               +{(test_acc - 0.3524) * 100:.2f} pp")

# 14. Save Model
print("\n" + "="*70)
print("SAVING MODEL")
print("="*70)

model.save('hybrid_lstm_temporal.h5')
print("✅ Model saved as 'hybrid_lstm_temporal.h5'")

import pickle
with open('scaler_seq.pkl', 'wb') as f:
    pickle.dump(scaler_seq, f)
with open('scaler_temporal.pkl', 'wb') as f:
    pickle.dump(scaler_temporal, f)
print("✅ Scalers saved")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"\n🎯 Final Hybrid Model Accuracy: {test_acc:.2%}")
print("\nModel Architecture:")
print("  LSTM Branch:")
print("    - Bidirectional LSTM (128 units)")
print("    - Bidirectional LSTM (64 units)")
print("    - LSTM (32 units)")
print("    - Processes 50 timesteps of motion data")
print("\n  Dense Branch:")
print("    - Processes 9 temporal features")
print("    - Inter-keystroke time (IKT) ⭐")
print("    - Button duration, velocity, position")
print("\n  Combined:")
print("    - Concatenates both branches")
print("    - Final dense layers (64 → 32 → 10)")
print(f"\nThis model leverages BOTH:")
print(f"  ✓ Sequential motion patterns (trajectories)")
print(f"  ✓ Timing patterns (IKT, duration, velocity)")
print(f"\nResult: Best overall performance!")