import pandas as pd
import numpy as np
import glob
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import seaborn as sns
import matplotlib.pyplot as plt
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
import joblib

# ==========================================
# CONFIGURATION
# ==========================================
DATA_FOLDER = '/Users/jithu/Desktop/SenseKey_Data/1201/Clean'
WINDOW_SIZE = 8


def load_and_process_data(folder_path):
    all_files = glob.glob(os.path.join(folder_path, "*.csv"))
    print(f"Found {len(all_files)} CSV files. Processing...")

    data_list = []

    for filename in all_files:
        try:
            df = pd.read_csv(filename)

            # Basic validation
            if not {'accel_x', 'gyro_x', 'touch_x'}.issubset(df.columns):
                continue

            # --- Feature Engineering ---
            df['accel_mag'] = np.sqrt(df['accel_x'] ** 2 + df['accel_y'] ** 2 + df['accel_z'] ** 2)
            df['gyro_mag'] = np.sqrt(df['gyro_x'] ** 2 + df['gyro_y'] ** 2 + df['gyro_z'] ** 2)
            df['accel_z_dynamic'] = df['accel_z'] - 9.8

            sensor_cols = [
                'accel_x', 'accel_y', 'accel_z',
                'gyro_x', 'gyro_y', 'gyro_z',
                'accel_mag', 'gyro_mag', 'accel_z_dynamic'
            ]

            for col in sensor_cols:
                df[f'{col}_mean'] = df[col].rolling(window=WINDOW_SIZE, min_periods=1).mean()
                df[f'{col}_std'] = df[col].rolling(window=WINDOW_SIZE, min_periods=1).std().fillna(0)

            # Filtering for button presses
            presses = df[df['event_type'] == 'button_press'].copy()
            if presses.empty: continue

            features = [
                'digit_pressed',
                'touch_x', 'touch_y',
                'rot_x', 'rot_y', 'rot_z', 'rot_scalar',
                'accel_x_mean', 'accel_y_mean', 'accel_z_mean',
                'gyro_x_mean', 'gyro_y_mean', 'gyro_z_mean',
                'accel_mag_mean', 'gyro_mag_mean', 'accel_z_dynamic_mean',
                'accel_mag_std', 'gyro_mag_std'
            ]

            available_cols = [c for c in features if c in df.columns]
            if 'digit_pressed' in available_cols:
                subset = presses[available_cols]
                data_list.append(subset)

        except Exception as e:
            print(f"Error: {e}")

    if not data_list: return None
    return pd.concat(data_list, ignore_index=True).dropna()


if __name__ == "__main__":
    # 1. Load Data
    df = load_and_process_data(DATA_FOLDER)

    if df is not None:
        print(f"\nTotal Training Samples: {len(df)}")

        X = df.drop('digit_pressed', axis=1)
        y = df['digit_pressed'].astype(int)  # Target as Integer

        # 2. Train/Test Split (Raw Data)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # 3. Create Pipeline (Scaler + Classifier)
        # This is the MAGIC STEP. It bundles the math into one object.
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
        ])

        print("Training Pipeline (Scaler + RF)...")
        pipeline.fit(X_train, y_train)

        # 4. Evaluate
        print("Evaluating...")
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"\n>>> FINAL MODEL ACCURACY: {accuracy * 100:.2f}% <<<\n")
        print(classification_report(y_test, y_pred))

        # 5. Save ONNX (The Full Pipeline)
        print("Converting Pipeline to ONNX...")
        initial_type = [('float_input', FloatTensorType([None, 17]))]

        # We convert the 'pipeline', not just 'clf'
        onx = convert_sklearn(pipeline, initial_types=initial_type)

        with open("pin_model.onnx", "wb") as f:
            f.write(onx.SerializeToString())
        print("[SUCCESS] Saved 'pin_model.onnx'")

        # 6. Save PKL
        joblib.dump(pipeline, 'pin_model.pkl')
        print("[SUCCESS] Saved 'pin_model.pkl'")