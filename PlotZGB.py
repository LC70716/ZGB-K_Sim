import csv
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import numpy as np
import seaborn as sns
import pandas as pd
from matplotlib.lines import Line2D

def moving_average(data, window_size=5):
    if window_size < 1:
        return data
    else:
        return np.convolve(data, np.ones(window_size)/window_size, mode='same')

def normal_round(arr, decimals=0):
    # Round the array to the specified number of decimal places.
    multiplier = 10 ** decimals
    return np.floor(arr * multiplier + np.sign(arr)*0.5) / multiplier

def plot_density_histograms(csv_path: Path, output_dir: Path = Path("histograms"), data_type: str = "density"):
    # Create output directory for histograms
    output_dir.mkdir(exist_ok=True)
    
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        
        for row_idx, row in enumerate(reader):
            # Convert all values to floats
            data = list(map(float, row))

            if data_type == "density":
            # First two elements are alpha and beta
                Y, K = data[:2]
                densities = np.array(data[2:])
                densities = normal_round(densities, 4)
                #densities = reject_outliers(densities)
                df = pd.DataFrame(densities, columns=['Density'])
                
            # Create figure for each histogram
                fig, ax = plt.subplots(figsize=(10, 6))
                
                p = sns.histplot(data=df, x='Density', stat='probability', binrange=(0,1), bins=100)
            
                plt.title(f"Density Distribution (Y={Y:.6f}, K={K:.6f})")
                plt.xlabel("Density")
                plt.ylabel("Probability Density")
                plt.grid(True, alpha=0.3)
                        
            # Save to histograms directory
            filename = output_dir / f"histogram_Y{Y:.6f}_K{K:.6f}.png"
            if filename.exists():
                print(f"File {filename} already exists. Skipping plot.")
            else:
                plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close()  # Close figure to free memory
            
def plot_Variance(csv_paths: list, L_values: list, output_dir: Path = Path("variance_plots")):
    """
    Plot variance vs Y for each L value.
    
    Parameters:
    - csv_paths: List of paths to CSV files for different L values
    - L_values: List of corresponding L values
    - output_dir: Directory to save the plots
    """
    output_dir.mkdir(exist_ok=True)
    
    # Define markers and colors for different L values
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', 'h', '8', 'H', 'd']
    colors = plt.cm.viridis(np.linspace(0, 1, len(L_values)))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for path, L, marker, color in zip(csv_paths, L_values, markers, colors):
        # Read all data for this L
        data = pd.read_csv(path, header=None)
        Y_values = data[0]  # First column contains Y values
        variances = []
        
        # Calculate variance for each Y value
        for _, row in data.iterrows():
            densities = np.array(row[2:])  # Skip Y and K values
            #variance = np.var(densities)*L**2  # Scale variance by L^2
            variance = (np.mean(densities**2) - np.mean(densities)**2)*L**2 
            variances.append(variance)
        
        window_size = 3  # Choose your smoothing window
        if len(variances) > 70:
            window_size = 5
        variances_smoothed = moving_average(variances, window_size)
        Y_valid = Y_values[int(window_size/2):int(-window_size/2)]
        variances_valid = variances_smoothed[int(window_size/2):int(-window_size/2)]
        # Plot variance vs Y for this L
        ax.plot(Y_valid, variances_valid, '-', color=color, marker=marker,
               label=f'L = {L}', markersize=6, linewidth=1.5)
    
    ax.set_title('Density Variance vs Y')
    ax.set_xlabel('Y')
    ax.set_ylabel('Variance')
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Save plot
    filename = output_dir / "density_variance.png"

    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

def plot_mean(csv_paths: list, L_values: list, output_dir: Path = Path("mean_plots")):
    """
    Plot mean density vs Y for each L value.
    
    Parameters:
    - csv_paths: List of paths to CSV files for different L values
    - L_values: List of corresponding L values
    - output_dir: Directory to save the plots
    """
    output_dir.mkdir(exist_ok=True)
    
    # Define markers and colors for different L values
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', 'h', '8', 'H', 'd']
    colors = plt.cm.viridis(np.linspace(0, 1, len(L_values)))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for path, L, marker, color in zip(csv_paths, L_values, markers, colors):
        # Read all data for this L
        data = pd.read_csv(path, header=None)
        Y_values = data[0]  # First column contains Y values
        means = []
        print(f"L={L}, marker={marker}, color={color}")
        print('Reading data from:', path)
        
        # Calculate mean for each Y value
        for _, row in data.iterrows():
            densities = np.array(row[2:])  # Skip Y and K values
            mean = np.mean(densities)
            means.append(mean)
        window_size = 3  # Choose your smoothing window
        means_smoothed = moving_average(means, window_size)
        Y_valid = Y_values[int(window_size/2):int(-window_size/2)]
        means_valid = means_smoothed[int(window_size/2):int(-window_size/2)]
        ax.plot(Y_valid, means_valid, '-', color=color, marker=marker,
                label=f'L = {L}', markersize=6, linewidth=1.5)
    
    ax.set_title('Mean Density vs Y')
    ax.set_xlabel('Y')
    ax.set_ylabel('Mean Density')
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Save plot
    filename = output_dir / "density_mean.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    
def plotU2(csv_paths: list, L_values: list, output_dir: Path = Path("U2_plots")):
    """
    Plot U2 vs Y for each L value.
    
    Parameters:
    - csv_paths: List of paths to CSV files for different L values
    - L_values: List of corresponding L values
    - output_dir: Directory to save the plots
    """
    output_dir.mkdir(exist_ok=True)
    
    # Define markers and colors for different L values
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', 'h', '8', 'H', 'd']
    colors = plt.cm.viridis(np.linspace(0, 1, len(L_values)))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for path, L, marker, color in zip(csv_paths, L_values, markers, colors):
        # Read all data for this L
        data = pd.read_csv(path, header=None)
        Y_values = data[0]  # First column contains Y values
        U2_values = []
        
        # Calculate U2 for each Y value
        for _, row in data.iterrows():
            densities = np.array(row[2:])  # Skip Y and K values
            if np.mean(densities) != 0:
               U2 = np.mean(densities**2) / np.mean(densities)**2
            else:
               U2 = 0
            U2_values.append(U2)
        
        window_size = 3  
        U2_smoothed = moving_average(U2_values, window_size)
        Y_valid = Y_values[int(window_size/2):int(-window_size/2)]
        U2_valid = U2_smoothed[int(window_size/2):int(-window_size/2)]
        
        # Plot U2 vs Y for this L
        ax.plot(Y_valid, U2_valid, '-', color=color, marker=marker,
                label=f'L = {L}', markersize=6, linewidth=1.5)
    
    ax.set_title('U2 vs Y')
    ax.set_xlabel('Y')
    ax.set_ylabel('U2')
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Save plot
    filename = output_dir / "U2_vs_Y.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    
def plotU4(csv_paths: list, L_values: list, output_dir: Path = Path("U4_plots")):
    """
    Plot U4 vs Y for each L value.
    
    Parameters:
    - csv_paths: List of paths to CSV files for different L values
    - L_values: List of corresponding L values
    - output_dir: Directory to save the plots
    """
    output_dir.mkdir(exist_ok=True)
    
    # Define markers and colors for different L values
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p', 'h', '8', 'H', 'd']
    colors = plt.cm.viridis(np.linspace(0, 1, len(L_values)))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    for path, L, marker, color in zip(csv_paths, L_values, markers, colors):
        # Read all data for this L
        data = pd.read_csv(path, header=None)
        Y_values = data[0]  # First column contains Y values
        U4_values = []
        
        # Calculate U4 for each Y value
        for _, row in data.iterrows():
            densities = np.array(row[2:])  # Skip Y and K values
            if np.mean(densities) != 0:
               U4 = 1 - (np.mean(densities**4) / (3*(np.mean(densities)**2)))
            else:
               U4 = 0
            U4_values.append(U4)
        
        window_size = 3  # Choose your smoothing window
        if len(U4_values) > 70:
            window_size = 5
        U4_smoothed = moving_average(U4_values, window_size)
        Y_valid = Y_values[int(window_size/2):int(-window_size/2)]
        U4_valid = U4_smoothed[int(window_size/2):int(-window_size/2)]
        
        # Plot U4 vs Y for this L
        ax.plot(Y_valid, U4_valid, '-', color=color, marker=marker,
                label=f'L = {L}', markersize=6, linewidth=1.5)
    
    ax.set_title('U4 vs Y')
    ax.set_xlabel('Y')
    ax.set_ylabel('U4')
    ax.grid(True, alpha=0.3)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Save plot
    filename = output_dir / "U4_vs_Y.png"
    plt.savefig(filename, dpi=150, bbox_inches='tight') 

def plot_quantity_batch(data_structure: dict, quantity_calculator: callable, 
                                 ylabel: str, title: str, output_dir: Path, filename: str):
    """
    Generates a single plot for a quantity from a flexible data structure
    where each K can have a different set of L values.
    
    - Color distinguishes K values.
    - Marker shape distinguishes L values.
    
    Parameters:
    - data_structure: A nested dict: {K_val: {L_val: path_to_csv, ...}, ...}
    - quantity_calculator: A function(densities, L) that returns the quantity of interest.
    - ylabel: The label for the y-axis.
    - title: The title of the plot.
    - output_dir: The directory where the plot will be saved.
    - filename: The name of the output plot file
    """
    output_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 10))

    # --- Automatically detect all unique K and L values ---
    all_k_values = sorted(data_structure.keys())
    all_l_values = sorted(list(set(l for l_map in data_structure.values() for l in l_map.keys())))

    # --- Setup colors for K and markers for L ---
    k_colors_map = {k: color for k, color in zip(all_k_values, plt.cm.viridis(np.linspace(0, 1, len(all_k_values))))}
    
    l_markers = ['o', 's', '^', 'D', 'v', '<', 'p', 'h']
    l_markers_map = {l: marker for l, marker in zip(all_l_values, l_markers * (len(all_l_values) // len(l_markers) + 1))}

    for k_str, l_map in data_structure.items():
        color = k_colors_map[k_str]
        for l_val, path in l_map.items():
            marker = l_markers_map[l_val]

            if not path.exists():
                print(f"Skipping... File not found: {path}")
                continue
                
            data = pd.read_csv(path, header=None)
            y_values = data[0]
            calculated_values = [quantity_calculator(np.array(row[2:]), L=l_val) for _, row in data.iterrows()]
            
            window_size = 3 
            smoothed_values = moving_average(calculated_values, window_size)
            y_valid = y_values[int(window_size/2):int(-window_size/2)]
            smoothed_values = smoothed_values[int(window_size/2):int(-window_size/2)]

            ax.plot(y_valid, smoothed_values, '-', color=color, marker=marker, 
                    markersize=5, linewidth=1.5, alpha=0.9)

    # --- Custom Legends from detected values ---
    k_legend = [Line2D([0], [0], color=k_colors_map[k], lw=4, label=f'{k.replace("_", ".")}') for k in all_k_values]
    l_legend = [Line2D([0], [0], marker=l_markers_map[l], color='grey', label=f'{l}', markersize=8, linestyle='None') for l in all_l_values]
    
    legend1 = ax.legend(handles=k_legend, title="K Values", loc='best')
    ax.add_artist(legend1)
    ax.legend(handles=l_legend, title="L Values", loc='lower left', bbox_to_anchor=(1.02, 0))

    ax.set_title(title, fontsize=16)
    ax.set_xlabel('Y', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax.set_xlim(left = 0.515)
    
    plt.savefig(output_dir / filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f" batch plot saved to {output_dir / filename}")


def plot_mean_batch(data_structure: dict, output_dir: Path = Path("batch_analysis_plots")):
    calculator = lambda densities, L: np.mean(densities)
    plot_quantity_batch(data_structure, calculator,
                                 ylabel='Mean Density', title='Mean Density vs. Y ',
                                 output_dir=output_dir, filename='batch_mean_density.png')

def plot_variance_batch(data_structure: dict, output_dir: Path = Path("batch_analysis_plots")):
    calculator = lambda densities, L: (np.mean(densities**2) - np.mean(densities)**2) * L**2
    plot_quantity_batch(data_structure, calculator,
                                 ylabel='Variance * $L^2$', title='Scaled Density Variance vs. Y ',
                                 output_dir=output_dir, filename='batch_variance.png')

def plot_u2_batch(data_structure: dict, output_dir: Path = Path("batch_analysis_plots")):
    def u2_calculator(densities, L):
        mean_dens_sq = np.mean(densities)**2
        return np.mean(densities**2) / mean_dens_sq if mean_dens_sq != 0 else 0
    plot_quantity_batch(data_structure, u2_calculator,
                                 ylabel='$U_2 = \\langle \\rho^2 \\rangle / \\langle \\rho \\rangle^2$', title='Cumulant $U_2$ vs. Y ',
                                 output_dir=output_dir, filename='batch_U2.png')

if __name__ == "__main__":
    
    ###### SINGLE K PLOT GENERATION ######
    base_path = Path(r"") ###### YOUR BASE PATH HERE ######
    N_values = [30,40,50,80] #30,40,50,60,80,100
    csv_paths = [
        base_path / f"K0_03_Full{N}.csv"
        for N in N_values
    ]

    for i in range(len(csv_paths)):
        # Create histograms for each CSV file
        plot_density_histograms(csv_paths[i], Path(f"histograms{N_values[i]}"), data_type="density")
        print(f"Histograms saved to {Path('histograms')}.")
    plot_Variance(csv_paths, N_values, Path("variance_plots"))
    print("Variance plots saved to variance_plots directory.")
    plot_mean(csv_paths, N_values, Path("mean_plots"))
    print("Mean plots saved to mean_plots directory.")
    plotU2(csv_paths, N_values, Path("U2_plots"))
    print("U2 plots saved to U2_plots directory.")
    plotU4(csv_paths, N_values, Path("U4_plots"))
    print("U4 plots saved to U4_plots directory.")
    
    ###### MULTIPLE K PLOT GENERATION ######
    print("Batch plot generation")
    
    base_dir = Path(r"") ###### YOUR BASE PATH HERE ######

    # Define the K and L values for each K to plot
    files_to_plot = {
        "0_01": [30,40,50,80], 
        "0_015": [20,30,40,50],
        "0_02": [30,40,50,80],
        "0_025": [20,30,40,50],
        "0_03": [30,40,50,80],
        "0_035": [20,30,40,50],
    }

    #build nested dictionary data structure
    data_structure = {}
    for k_str, l_values in files_to_plot.items():
        data_structure[k_str] = {}
        for l_val in l_values:
            file_path = base_dir / f"K{k_str}" / f"K{k_str}_Full{l_val}.csv"
            data_structure[k_str][l_val] = file_path

    output_directory = Path("batch_analysis")
    
    plot_mean_batch(data_structure, output_dir=output_directory)
    plot_variance_batch(data_structure, output_dir=output_directory)
    plot_u2_batch(data_structure, output_dir=output_directory)