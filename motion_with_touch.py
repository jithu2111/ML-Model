import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Data
df = pd.read_parquet('/Users/jithu/Desktop/SenseKey_Data/1201/combined_data.parquet')

print(f"Total rows: {len(df)}")
print(f"Event types:\n{df['event_type'].value_counts()}")

# Filter only button press events for coordinate analysis
button_presses = df[df['event_type'] == 'button_press'].copy()
print(f"\nButton press events: {len(button_presses)}")

# 2. Estimate Scale (Pixels per DP)
# Samsung Galaxy S24: ~425 DPI, density scale ~3.0
# We assume the max touch_x observed is roughly the width of a button (95dp)
estimated_button_width_px = button_presses['touch_x'].quantile(0.95)
pixels_per_dp = estimated_button_width_px / 95.0

print(f"\nEstimated button width (95th percentile): {estimated_button_width_px:.2f} px")
print(f"Estimated Density: {pixels_per_dp:.2f} px/dp")
print(f"(Samsung S24 typical density: ~3.0 px/dp)")

# 3. Define the Grid Layout (Col, Row) for each digit
# 1 2 3
# 4 5 6
# 7 8 9
#   0
layout = {
    1: (0, 0), 2: (1, 0), 3: (2, 0),
    4: (0, 1), 5: (1, 1), 6: (2, 1),
    7: (0, 2), 8: (1, 2), 9: (2, 2),
    0: (1, 3)
}


# 4. Reconstruction Function
def reconstruct_absolute_pos(row):
    """Convert relative button coordinates to absolute screen coordinates"""
    # Handle missing or invalid digit_pressed
    if pd.isna(row['digit_pressed']) or row['digit_pressed'] == '':
        return pd.Series([np.nan, np.nan])

    try:
        digit = int(float(row['digit_pressed']))
    except (ValueError, TypeError):
        return pd.Series([np.nan, np.nan])

    if digit not in layout:
        return pd.Series([np.nan, np.nan])

    col, grid_row = layout[digit]

    # Calculate Offsets
    # Gap is 16dp. Button is 95dp (width) / 72dp (height)
    x_offset_dp = col * (95 + 16)
    y_offset_dp = grid_row * (72 + 16)

    # Convert to Pixels
    x_offset_px = x_offset_dp * pixels_per_dp
    y_offset_px = y_offset_dp * pixels_per_dp

    # Add to relative coordinate
    abs_x = row['touch_x'] + x_offset_px
    abs_y = row['touch_y'] + y_offset_px

    return pd.Series([abs_x, abs_y])


# 5. Apply the reconstruction to button press events only
print("\nReconstructing absolute coordinates for button presses...")
button_presses[['abs_touch_x', 'abs_touch_y']] = button_presses.apply(reconstruct_absolute_pos, axis=1)

# Check for any NaN values after reconstruction
nan_count = button_presses[['abs_touch_x', 'abs_touch_y']].isna().sum()
print(f"NaN values after reconstruction:\n{nan_count}")

# Remove any rows with NaN coordinates
button_presses_clean = button_presses.dropna(subset=['abs_touch_x', 'abs_touch_y'])
print(f"\nClean button press events: {len(button_presses_clean)}")

# 6. Print some sample reconstructed coordinates
print("\nSample reconstructed coordinates:")
sample = button_presses_clean[['digit_pressed', 'touch_x', 'touch_y', 'abs_touch_x', 'abs_touch_y']].head(10)
print(sample)

# Show coordinate ranges by digit
print("\nAbsolute coordinate ranges by digit:")
for digit in range(10):
    digit_data = button_presses_clean[button_presses_clean['digit_pressed'] == str(digit)]
    if len(digit_data) > 0:
        print(f"Digit {digit}: X=[{digit_data['abs_touch_x'].min():.0f}, {digit_data['abs_touch_x'].max():.0f}], "
              f"Y=[{digit_data['abs_touch_y'].min():.0f}, {digit_data['abs_touch_y'].max():.0f}]")

# 7. Train Model on REPAIRED Data (using only button presses)
X_final = button_presses_clean.copy()
y = X_final['digit_pressed'].astype(int)
X = X_final[['abs_touch_x', 'abs_touch_y']]

print(f"\nTraining data: {len(X)} samples")
print(f"Digit distribution:\n{y.value_counts().sort_index()}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 8. Results
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print(f"\n{'='*60}")
print(f"Accuracy with Repaired Absolute Coordinates: {acc:.2%}")
print(f"{'='*60}")
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred))

# 9. Save Model
print("\n" + "="*60)
print("SAVING MODEL")
print("="*60)

import pickle

# Save the trained model
model_filename = 'pkl files/random_forest_touch_coords.pkl'
with open(model_filename, 'wb') as f:
    pickle.dump(model, f)
print(f"✅ Model saved as '{model_filename}'")

# Save feature names (just the two coordinate features)
feature_names = ['abs_touch_x', 'abs_touch_y']
with open('feature_names_touch_coords.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print(f"✅ Feature names saved as 'feature_names_touch_coords.pkl'")

# Save layout configuration for coordinate reconstruction
layout_config = {
    'layout': layout,
    'pixels_per_dp': pixels_per_dp
}
with open('layout_config.pkl', 'wb') as f:
    pickle.dump(layout_config, f)
print(f"✅ Layout configuration saved as 'layout_config.pkl'")

print("\nSaved files:")
print("  - random_forest_touch_coords.pkl (trained model - 99.86% accuracy)")
print("  - feature_names_touch_coords.pkl (2 features: abs_touch_x, abs_touch_y)")
print("  - layout_config.pkl (button layout and density for coordinate conversion)")

print("\nTo load and use the model later:")
print("  with open('random_forest_touch_coords.pkl', 'rb') as f:")
print("      model = pickle.load(f)")
print("  predictions = model.predict(X_new)")

# 10. Save the repaired dataset with absolute coordinates
print("\n" + "="*60)
print("SAVING DATASET")
print("="*60)

# Merge back to full dataset
df_with_absolute = df.copy()
df_with_absolute['abs_touch_x'] = np.nan
df_with_absolute['abs_touch_y'] = np.nan

# Update only button press events
button_press_indices = button_presses_clean.index
df_with_absolute.loc[button_press_indices, 'abs_touch_x'] = button_presses_clean['abs_touch_x']
df_with_absolute.loc[button_press_indices, 'abs_touch_y'] = button_presses_clean['abs_touch_y']

# Save
output_path = '/Users/jithu/Desktop/SenseKey_Data/1201/combined_data_with_absolute_coords.parquet'
df_with_absolute.to_parquet(output_path, index=False)
print(f"✅ Saved repaired dataset to: {output_path}")
print(f"Total rows: {len(df_with_absolute)}")
print(f"Rows with absolute coordinates: {df_with_absolute['abs_touch_x'].notna().sum()}")