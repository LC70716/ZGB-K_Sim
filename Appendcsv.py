import pandas as pd
from pathlib import Path

def append_csv(file1, file2, output_file):
    # Read both CSV files
    df1 = pd.read_csv(file1, header=None)
    df2 = pd.read_csv(file2, header=None)
    # Concatenate them
    combined = pd.concat([df1, df2], ignore_index=True)
    combined_sorted = combined.sort_values(by=0)
    # Save to new file
    combined_sorted.to_csv(output_file, index=False, header=False)
    
file1 = Path(r"")
file2 = Path(r"")
output_file = Path(r"")
append_csv(file1, file2, output_file)