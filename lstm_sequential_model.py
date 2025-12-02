import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

print("="*70)
print("LSTM SEQUENTIAL MODEL FOR PIN PREDICTION")
print("Capturing Temporal Motion Patterns")
print("="*70)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# 1. Load Data
print("\nLoading data...")
df = pd.read_parquet('/Users/jithu/Desktop/SenseKey_Data/1201/combined_data.parquet')

# Clean Data
df = df.dropna(subset=['digit_pressed'])
df['digit_pressed'] = df['digit_pressed'].astype(int)

print(f"Total rows: {len(df)}")

# Create Segments (group by button press)
df['segment_id'] = (df['digit_position'] != df['digit_position'].shift()).cumsum()

# Sort by time to ensure temporal ordering
df = df.sort_values(['segment_id', 'timestamp_ms'])

print(f"Total segments (button presses): {df['segment_id'].nunique()}")

# 2. Select Features for Sequential Modeling
print("\n" + "="*70)
print("FEATURE SELECTION FOR LSTM")
print("="*70)

# Use all motion sensor features (these vary over time)
sequence_features = [
    'accel_x', 'accel_y', 'accel_z', 'accel_magnitude',
    'gyro_x', 'gyro_y', 'gyro_z', 'gyro_magnitude',
    'rot_x', 'rot_y', 'rot_z', 'rot_scalar',
    'time_from_start_ms'  # Include time as a feature
]

# Filter to only features that exist
sequence_features = [f for f in sequence_features if f in df.columns]

print(f"Sequential features: {len(sequence_features)}")
for feat in sequence_features:
    print(f"  - {feat}")

# 3. Create Sequences (Fixed-length time windows)
print("\n" + "="*70)
print("CREATING SEQUENCES")
print("="*70)

# We'll use a fixed sequence length (pad or truncate)
SEQUENCE_LENGTH = 50  # Use last 50 samples before button press

def create_sequences(group, seq_len=SEQUENCE_LENGTH):
    """Create fixed-length sequences from each segment"""
    # Sort by time
    group = group.sort_values('time_from_start_ms')

    # Extract feature values
    sequence = group[sequence_features].values

    # Get label
    label = group['digit_pressed'].iloc[0]

    # Pad or truncate to fixed length
    if len(sequence) < seq_len:
        # Pad with zeros at the beginning
        padding = np.zeros((seq_len - len(sequence), len(sequence_features)))
        sequence = np.vstack([padding, sequence])
    else:
        # Take the last seq_len samples (most recent before button press)
        sequence = sequence[-seq_len:]

    return sequence, label

print(f"Creating sequences of length {SEQUENCE_LENGTH}...")

sequences = []
labels = []

for segment_id, group in df.groupby('segment_id'):
    # Only process segments with valid labels
    if group['digit_pressed'].iloc[0] in range(10):
        seq, label = create_sequences(group)
        sequences.append(seq)
        labels.append(label)

sequences = np.array(sequences)
labels = np.array(labels)

print(f"Total sequences created: {len(sequences)}")
print(f"Sequence shape: {sequences.shape}")
print(f"  - Samples: {sequences.shape[0]}")
print(f"  - Time steps: {sequences.shape[1]}")
print(f"  - Features per time step: {sequences.shape[2]}")

# Check for NaN/Inf
print(f"\nData quality check:")
print(f"  NaN values: {np.isnan(sequences).sum()}")
print(f"  Inf values: {np.isinf(sequences).sum()}")

# Replace NaN/Inf with 0
sequences = np.nan_to_num(sequences, nan=0.0, posinf=0.0, neginf=0.0)

print(f"\nLabel distribution:")
unique, counts = np.unique(labels, return_counts=True)
for digit, count in zip(unique, counts):
    print(f"  Digit {int(digit)}: {count}")

# 4. Normalize Features
print("\n" + "="*70)
print("NORMALIZATION")
print("="*70)

# Reshape for normalization (samples * timesteps, features)
original_shape = sequences.shape
sequences_reshaped = sequences.reshape(-1, sequences.shape[-1])

# Fit scaler
scaler = StandardScaler()
sequences_normalized = scaler.fit_transform(sequences_reshaped)

# Reshape back to (samples, timesteps, features)
sequences = sequences_normalized.reshape(original_shape)

print("Features normalized using StandardScaler")

# 5. Split Data
print("\n" + "="*70)
print("TRAIN/TEST SPLIT")
print("="*70)

X_train, X_test, y_train, y_test = train_test_split(
    sequences, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"Train samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Convert labels to categorical (one-hot encoding)
y_train_cat = to_categorical(y_train, num_classes=10)
y_test_cat = to_categorical(y_test, num_classes=10)

# 6. Build LSTM Model
print("\n" + "="*70)
print("BUILDING LSTM MODEL")
print("="*70)

model = Sequential([
    # First LSTM layer (bidirectional to capture patterns in both directions)
    Bidirectional(LSTM(128, return_sequences=True),
                  input_shape=(SEQUENCE_LENGTH, len(sequence_features))),
    Dropout(0.3),

    # Second LSTM layer
    Bidirectional(LSTM(64, return_sequences=True)),
    Dropout(0.3),

    # Third LSTM layer (no return_sequences for final layer)
    LSTM(32),
    Dropout(0.3),

    # Dense layers
    Dense(64, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),

    Dense(32, activation='relu'),
    Dropout(0.2),

    # Output layer (10 digits)
    Dense(10, activation='softmax')
])

# Compile model
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print(model.summary())

# 7. Train Model
print("\n" + "="*70)
print("TRAINING LSTM MODEL")
print("="*70)

# Callbacks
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

# Train
history = model.fit(
    X_train, y_train_cat,
    validation_split=0.2,
    epochs=100,
    batch_size=32,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# 8. Evaluate Model
print("\n" + "="*70)
print("EVALUATION")
print("="*70)

# Predict
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

# Accuracy
test_acc = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {test_acc:.2%}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 9. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=range(10), yticklabels=range(10))
plt.title(f'LSTM Model - Confusion Matrix\nAccuracy: {test_acc:.2%}')
plt.xlabel('Predicted Digit')
plt.ylabel('True Digit')
plt.tight_layout()
plt.savefig('confusion_matrix_lstm.png')
print("\n✅ Confusion matrix saved as 'confusion_matrix_lstm.png'")

# 10. Training History Plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy plot
axes[0].plot(history.history['accuracy'], label='Train Accuracy')
axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
axes[0].set_title('Model Accuracy over Epochs')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].legend()
axes[0].grid(True)

# Loss plot
axes[1].plot(history.history['loss'], label='Train Loss')
axes[1].plot(history.history['val_loss'], label='Validation Loss')
axes[1].set_title('Model Loss over Epochs')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.savefig('lstm_training_history.png')
print("✅ Training history saved as 'lstm_training_history.png'")

# 11. Per-Digit Accuracy
print("\n" + "="*70)
print("PER-DIGIT ACCURACY")
print("="*70)

for digit in range(10):
    mask = y_test == digit
    if mask.sum() > 0:
        digit_acc = accuracy_score(y_test[mask], y_pred[mask])
        print(f"Digit {digit}: {digit_acc:.2%} ({mask.sum()} samples)")

# 12. Comparison Summary
print("\n" + "="*70)
print("ACCURACY COMPARISON")
print("="*70)

print("\nProgression of Models:")
print(f"  1. Random Forest (Motion only):        30.95%")
print(f"  2. Random Forest (Motion + Temporal):  35.24%")
print(f"  3. LSTM (Sequential patterns):         {test_acc:.2%}")
print(f"\nTotal improvement from baseline:        +{(test_acc - 0.3095) * 100:.2f} percentage points")

# 13. Save Model
print("\n" + "="*70)
print("SAVING MODEL")
print("="*70)

model.save('lstm_pin_predictor.h5')
print("✅ Model saved as 'lstm_pin_predictor.h5'")

# Save scaler for future use
import pickle
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✅ Scaler saved as 'scaler.pkl'")

print("\n" + "="*70)
print("SUMMARY")
print("="*70)
print(f"\n✅ LSTM Model Accuracy: {test_acc:.2%}")
print(f"\nKey Advantages of LSTM:")
print(f"  - Captures temporal dependencies in motion patterns")
print(f"  - Learns sequential patterns (e.g., acceleration → deceleration)")
print(f"  - Bidirectional processing (looks at patterns both ways)")
print(f"  - Better at distinguishing similar digits through motion trajectories")
print(f"\nModel trained on {len(X_train)} sequences")
print(f"Each sequence: {SEQUENCE_LENGTH} time steps × {len(sequence_features)} features")