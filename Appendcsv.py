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
    
file1 = Path(r"C:\Users\conti\Desktop\Magistrale\ComplexSystems\Code\Scaled\K0_035\K0_035_Y0_530_0_550_20_ZGBScaled50.csv")
file2 = Path(r"C:\Users\conti\Desktop\Magistrale\ComplexSystems\Code\Scaled\K0_035\K0_035_Supplementary_ZGBScaled50.csv")
output_file = Path(r"C:\Users\conti\Desktop\Magistrale\ComplexSystems\Code\Scaled\K0_035\K0_035_Full50.csv")
append_csv(file1, file2, output_file)