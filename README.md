# ZGB Simulation and Analysis

This project simulates the ZGB (Ziff-Gulari-Barshad) model for catalytic surface reactions and provides tools for analyzing simulation results. It includes Python scripts for running simulations, processing output data, and generating plots for statistical analysis.

## Project Structure

- `ZGB.py`: Main simulation code for the ZGB model. Generates density interval data for various lattice sizes and parameters.
- `PlotZGB.py`: Analysis and plotting utilities for simulation results. Generates mean, variance, U2, U4, and batch plots from CSV data.
- `ZGBFits.py`: Performs finite-size scaling fits on U2 and variance peaks, saving fit results and plots.
- `Appendcsv.py`: Utility to concatenate and sort multiple CSV files.
- `Results/`: Contains simulation output CSVs and generated plots, organized by parameter values.

## Usage

### 1. Run Simulations

Edit and execute `ZGB.py` to generate simulation data. Output CSVs will be saved in the `Results` directory, e.g., `Results/K0_035/K0_035_Full30.csv`.

### 2. Analyze and Plot Results

Use `PlotZGB.py` to generate plots:
- Mean density vs Y
- Variance vs Y
- U2 and U4 cumulants vs Y
- Batch analysis across multiple K and L values

Configure paths and parameters at the top of the script before running.

### 3. Finite-Size Scaling Fits

Run `ZGBFits.py` to perform scaling fits on U2 and variance peaks. Fit results and plots are saved in corresponding subdirectories under `Results`.

### 4. CSV Utilities

Use `Appendcsv.py` to merge and sort CSV files as needed.

## Dependencies

- numpy
- pandas
- matplotlib
- seaborn
- joblib
- tqdm

Install dependencies with:

```sh
pip install numpy pandas matplotlib seaborn joblib tqdm
```

## Output Organization

- `Results/K0_xx/`: Simulation CSVs for each K value and lattice size.
- `Results/K0_xx_U2_Fits/`, `Results/K0_xx_Var_Fits/`: Fit plots and results.
- `Results/batch_analysis/`: Batch plots across multiple K and L values.

## Customization

- Adjust simulation parameters (K, N_sites, Y ranges) in `ZGB.py`.
- Change plotting options and batch analysis settings in `PlotZGB.py`.
- Update fit settings in `ZGBFits.py`.
