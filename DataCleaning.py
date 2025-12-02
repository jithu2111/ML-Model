import pandas as pd
import glob
import os

# --- CONFIGURATION ---
DATA_FOLDER = '/Users/jithu/Desktop/SenseKey_Data/1201/SenseKey'
FIXED_FOLDER = '/Users/jithu/Desktop/SenseKey_Data/1201/Clean'  # We will save clean files here
GLOBAL_Y_THRESHOLD = 500  # If Y < 500, it's definitely Local
# Offsets to convert Local -> Global (Approximate based on your logs)
# You can tweak these if you know the exact position of your Box
OFFSET_X = 0.0  # Usually small or 0 if buttons are centered
OFFSET_Y = 1190.0  # Based on (Global 1319 - Local 129) approx difference

if not os.path.exists(FIXED_FOLDER):
    os.makedirs(FIXED_FOLDER)

files = glob.glob(os.path.join(DATA_FOLDER, "*.csv"))
print(f"Checking {len(files)} files for coordinate mismatch...")

fixed_count = 0
for filepath in files:
    try:
        df = pd.read_csv(filepath)
        filename = os.path.basename(filepath)

        # Check if this file has valid touch data
        if 'touch_y' not in df.columns:
            continue

        # Detect if Local
        # We look at the max Y value in this file.
        # If it's small (e.g., 150), it's Local.
        max_y = df['touch_y'].max()

        if pd.notnull(max_y) and max_y < GLOBAL_Y_THRESHOLD:
            # FIX IT: Add Offset to make it Global
            df['touch_x'] = df['touch_x'] + OFFSET_X
            df['touch_y'] = df['touch_y'] + OFFSET_Y
            fixed_count += 1
            # Optional: Add a column to track we fixed it
            df['coordinate_fixed'] = True

        # Save to new folder
        df.to_csv(os.path.join(FIXED_FOLDER, filename), index=False)

    except Exception as e:
        print(f"Error processing {filepath}: {e}")

print(f"\n[DONE] Processed {len(files)} files.")
print(f"       Fixed {fixed_count} files that had Local Coordinates.")
print(f"       New dataset is in '{FIXED_FOLDER}'. Point your training script there.")