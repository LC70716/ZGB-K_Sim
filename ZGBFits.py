import csv
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np
import pandas as pd

def moving_average(data, window_size=5):
    if window_size < 1:
        return data
    else:
        return np.convolve(data, np.ones(window_size)/window_size, mode='same')

def K_to_Number(K):
    if '_' in K:
        return float(K[1] + '.' + K.split('_')[1])
    else:
        return float(K[1:])


def FitU2(csv_paths: list, L_values: list, output_dir: Path = Path("U2_Fits")):
    """
    Performs a finite-size scaling fit on the peak of the U2 Binder cumulant.
    Skips any file paths that do not exist.
    
    Parameters:
    - csv_paths: List of paths to CSV files for different L values.
    - L_values: List of corresponding L values.
    - output_dir: Directory to save the plots.
    """
    output_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 8))

    Y_max_values = []
    valid_L_values = []

    for path, L in zip(csv_paths, L_values):
        if not path.exists():
            print(f"Warning: File not found, skipping L={L}. Path: {path}")
            continue
        data = pd.read_csv(path, header=None)
        Y_values = data[0]
        U2_values = []
        
        # Calculate U2 for each Y value
        for _, row in data.iterrows():
            densities = np.array(row[2:])
            if np.mean(densities) != 0:
                U2 = np.mean(densities**2) / np.mean(densities)**2
            else:
                U2 = 0
            U2_values.append(U2)
        
        # Smooth data and find the peak Y value
        window_size = 3
        U2_smoothed = moving_average(U2_values, window_size)
        
        offset = len(Y_values) - len(U2_smoothed)
        Y_valid = Y_values[int(offset/2) : len(Y_values) - int(offset/2)]
        
        # Find the Y value corresponding to the max U2
        Y_Max_U2 = Y_valid.iloc[np.argmax(U2_smoothed)]
        
        Y_max_values.append(Y_Max_U2)
        valid_L_values.append(L)

    L_fit = np.array(valid_L_values)
    Y_max_fit = np.array(Y_max_values)

    # Perform the finite-size scaling fit
    x = 1 / (L_fit ** 2)
    y = Y_max_fit

    ax.plot(x, y, marker='o', markersize=5, linestyle='', label='Data')

    coeffs, cov = np.polyfit(x, y, 1, cov=True)
    slope, intercept = coeffs
    slope_err, intercept_err = np.sqrt(np.diag(cov))

    x_fit = np.linspace(0, max(x)*1.05, 200)
    fit_line = np.polyval(coeffs, x_fit)
    ax.plot(x_fit, fit_line, color='red', linestyle='--',
            label=f'Fit: y = {slope:.6f}x + {intercept:.6f}\n'
                  f'Intercept (Y0) = {intercept:.6f} ± {intercept_err:.2e}\n'
                  f'Slope = {slope:.6f} ± {slope_err:.2e}')
    
    xticks = np.append(ax.get_xticks(), 0)
    yticks = np.append(ax.get_yticks(), intercept)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_title('Finite-size scaling: $1/L^2$ vs $Y_{V}$ (Maximizing $U_2$)')
    ax.set_xlabel('$1/L^2$')
    ax.set_ylabel('$Y_{V}$')
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    filename = output_dir / "U2_scaling_fit.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    
    return intercept, intercept_err, slope, slope_err

def FitVar(csv_paths: list, L_values: list, output_dir: Path = Path("U2_Fits")):
    """
    Performs a finite-size scaling fit on the peak of the U2 Binder cumulant.
    Skips any file paths that do not exist.
    
    Parameters:
    - csv_paths: List of paths to CSV files for different L values.
    - L_values: List of corresponding L values.
    - output_dir: Directory to save the plots.
    """
    output_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 8))

    Y_max_values = []
    valid_L_values = []

    for path, L in zip(csv_paths, L_values):
        if not path.exists():
            print(f"Warning: File not found, skipping L={L}. Path: {path}")
            continue

        data = pd.read_csv(path, header=None)
        Y_values = data[0]
        Var_values = []
        
        for _, row in data.iterrows():
            densities = np.array(row[2:])
            Var = (np.mean(densities**2) - np.mean(densities)**2) * L**2
            Var_values.append(Var)
        
        window_size = 3
        Var_smoothed = moving_average(Var_values, window_size)

        offset = len(Y_values) - len(Var_smoothed)
        Y_valid = Y_values[int(offset/2) : len(Y_values) - int(offset/2)]
        
        Y_Max_Var = Y_valid.iloc[np.argmax(Var_smoothed)]
        
        Y_max_values.append(Y_Max_Var)
        valid_L_values.append(L)

    L_fit = np.array(valid_L_values)
    Y_max_fit = np.array(Y_max_values)

    x = 1 / (L_fit ** 2)
    y = Y_max_fit


    ax.plot(x, y, marker='o', markersize=5, linestyle='', label='Data')


    coeffs, cov = np.polyfit(x, y, 1, cov=True)
    slope, intercept = coeffs
    slope_err, intercept_err = np.sqrt(np.diag(cov))

    x_fit = np.linspace(0, max(x)*1.05, 200)
    fit_line = np.polyval(coeffs, x_fit)
    ax.plot(x_fit, fit_line, color='red', linestyle='--',
            label=f'Fit: y = {slope:.6f}x + {intercept:.6f}\n'
                  f'Intercept (Y0) = {intercept:.6f} ± {intercept_err:.2e}\n'
                  f'Slope = {slope:.6f} ± {slope_err:.2e}')
    xticks = np.append(ax.get_xticks(), 0)
    yticks = np.append(ax.get_yticks(), intercept)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_title('Finite-size scaling: $1/L^2$ vs $Y_{V}$ (Maximizing $\chi$)')
    ax.set_xlabel('$1/L^2$')
    ax.set_ylabel('$Y_{V}$')
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    filename = output_dir / "U2_scaling_fit.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    
    return intercept, intercept_err, slope, slope_err



if __name__ == "__main__":
    
    base_path = Path(r"") ###### YOUR BASE PATH HERE ######
    K_values = ['K0_01', 'K0_02', 'K0_03'] 
    N_values = [20,30,40,50,80]
    Y_0Values = np.array([])
    Y_0Values1 = np.array([])
    slopes = np.array([])
    slopes1 = np.array([])
    Y_0Errs = np.array([])
    Y_0Errs1 = np.array([])
    slopeErrs = np.array([])
    slopeErrs1 = np.array([])

    for K in K_values:
        csv_paths = [
            base_path / f"{K}/{K}_Full{N}.csv"
            for N in N_values
        ]
        intercept, intercept_err, slope, slope_err = FitU2(csv_paths, N_values, output_dir=base_path / f"{K}_U2_Fits")
        intercept1, intercept_err1, slope1, slope_err1 = FitVar(csv_paths, N_values, output_dir=base_path / f"{K}_Var_Fits")
        Y_0Values = np.append(Y_0Values, intercept)
        Y_0Values1 = np.append(Y_0Values1, intercept1)
        Y_0Errs = np.append(Y_0Errs, intercept_err)
        Y_0Errs1 = np.append(Y_0Errs1, intercept_err1)
        slopes = np.append(slopes, slope)
        slopes1 = np.append(slopes1, slope1)
        slopeErrs = np.append(slopeErrs, slope_err)
        slopeErrs1 = np.append(slopeErrs1, slope_err1)
        
    # Save Y_0, slopes, and their uncertainties to a CSV file
    output_file = base_path / "Y_0_and_slopesU2.csv"
    output_file1 = base_path / "Y_0_and_slopesVar.csv"
    with open(output_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['K', 'Y_0', 'Y_0_err', 'Slope', 'Slope_err'])
        for K, Y_0, Y_0_err, slope, slope_err in zip(K_values, Y_0Values, Y_0Errs, slopes, slopeErrs):
            writer.writerow([K_to_Number(K), Y_0, Y_0_err, slope, slope_err])
    with open(output_file1, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['K', 'Y_0', 'Y_0_err', 'Slope', 'Slope_err'])
        for K, Y_0, Y_0_err, slope, slope_err in zip(K_values, Y_0Values1, Y_0Errs1, slopes1, slopeErrs1):
            writer.writerow([K_to_Number(K), Y_0, Y_0_err, slope, slope_err])