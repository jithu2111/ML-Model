import pandas as pd
import os

# Configuration
INPUT_CSV = '/Users/jithu/Desktop/SenseKey_Data/1201/combined_data.csv'
OUTPUT_PARQUET = '/Users/jithu/Desktop/SenseKey_Data/1201/combined_data.parquet'

def convert_csv_to_parquet(csv_path, parquet_path):
    """
    Convert CSV file to Parquet format with compression.
    """
    print(f"Reading CSV file: {csv_path}")

    # Read CSV
    df = pd.read_csv(csv_path)

    print(f"  - Rows: {len(df):,}")
    print(f"  - Columns: {len(df.columns)}")

    # Get CSV file size
    csv_size = os.path.getsize(csv_path)
    print(f"  - CSV Size: {csv_size / (1024*1024):.2f} MB")

    # Write to Parquet with compression
    print(f"\nConverting to Parquet with Snappy compression...")
    df.to_parquet(parquet_path, compression='snappy', index=False)

    # Get Parquet file size
    parquet_size = os.path.getsize(parquet_path)
    print(f"  - Parquet Size: {parquet_size / (1024*1024):.2f} MB")

    # Calculate compression ratio
    compression_ratio = ((csv_size - parquet_size) / csv_size) * 100
    print(f"  - Space Saved: {compression_ratio:.1f}%")

    print(f"\n[SUCCESS] Parquet file saved to: {parquet_path}")

    # Verify by reading back
    print("\nVerifying Parquet file...")
    df_verify = pd.read_parquet(parquet_path)
    print(f"  - Verified {len(df_verify):,} rows")
    print(f"  - Data types preserved: {df_verify.dtypes.to_dict()}")

if __name__ == "__main__":
    convert_csv_to_parquet(INPUT_CSV, OUTPUT_PARQUET)