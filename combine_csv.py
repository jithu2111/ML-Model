import pandas as pd
import glob
import os

# Configuration
DATA_FOLDER = '/Users/jithu/Desktop/SenseKey_Data/1201/SenseKey'
OUTPUT_FILE = '/Users/jithu/Desktop/SenseKey_Data/1201/combined_data.csv'

def combine_csv_files(folder_path, output_path):
    """
    Combine all CSV files in a folder into one single CSV file.
    """
    # Find all CSV files
    all_files = glob.glob(os.path.join(folder_path, "*.csv"))
    print(f"Found {len(all_files)} CSV files in {folder_path}")

    if not all_files:
        print("No CSV files found!")
        return

    # List to hold dataframes
    df_list = []

    # Read each CSV file
    for i, filename in enumerate(all_files, 1):
        try:
            df = pd.read_csv(filename)
            df_list.append(df)
            print(f"[{i}/{len(all_files)}] Loaded {os.path.basename(filename)} - {len(df)} rows")
        except Exception as e:
            print(f"Error reading {filename}: {e}")

    if not df_list:
        print("No valid CSV files to combine!")
        return

    # Combine all dataframes
    print("\nCombining all data...")
    combined_df = pd.concat(df_list, ignore_index=True)

    # Save to output file
    combined_df.to_csv(output_path, index=False)

    print(f"\n[SUCCESS] Combined {len(all_files)} files into one CSV")
    print(f"Total rows: {len(combined_df)}")
    print(f"Total columns: {len(combined_df.columns)}")
    print(f"Output saved to: {output_path}")
    print(f"\nColumns: {list(combined_df.columns)}")

if __name__ == "__main__":
    combine_csv_files(DATA_FOLDER, OUTPUT_FILE)