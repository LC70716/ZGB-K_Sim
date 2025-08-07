import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm  
from joblib import Parallel, delayed
import csv

def get_neighbor_deltas(r, c, N_sites):
    """
    Calculates the relative coordinates (deltas) of valid neighbors for a site (r, c)
    on a square lattice of side N_sites. Handles boundary conditions.
    """
    deltas = []
    if N_sites == 1: # No neighbors on a 1x1 lattice
        return []

    if r == 0:  # Top row
        if c == 0:  # Top-left corner
            deltas = [(0, 1), (1, 0)]
        elif c == N_sites - 1:  # Top-right corner
            deltas = [(0, -1), (1, 0)]
        else:  # Top edge (not corners)
            deltas = [(0, -1), (0, 1), (1, 0)]
    elif r == N_sites - 1:  # Bottom row
        if c == 0:  # Bottom-left corner
            deltas = [(-1, 0), (0, 1)]
        elif c == N_sites - 1:  # Bottom-right corner
            deltas = [(-1, 0), (0, -1)]
        else:  # Bottom edge (not corners)
            deltas = [(-1, 0), (0, -1), (0, 1)]
    elif c == 0:  # Left edge (not top or bottom corners)
        deltas = [(-1, 0), (0, 1), (1, 0)]
    elif c == N_sites - 1:  # Right edge (not top or bottom corners)
        deltas = [(-1, 0), (0, -1), (1, 0)]
    else:  # Interior site
        deltas = [(-1, 0), (0, -1), (0, 1), (1, 0)]
    return deltas

def simulate_ZGB(N_sites, Y, K):
    """
    Simulate ZGB System
    Args:
        N_sites (int): side length of square lattice
        Y (float): CO adsorption probability (1-Y O2 adsorption probability)
        K (float): CO desorption rate
    """
    rng = np.random.default_rng()
    lattice = np.zeros((N_sites, N_sites), dtype = int) 
    num_steps = int(1e5*(N_sites**2)) # Number of measurement steps
    warmup_steps = int(1e4*(N_sites**2)) # Number of warmup steps
    
    #========= 0 = Vacant, 1 = CO, 2 = O =========#

    # Warmup phase to reach steady state
    for _ in range(warmup_steps):
        index1 = rng.integers(0, N_sites)  # Randomly select a site
        index2 = rng.integers(0, N_sites)
        decision = rng.random()

        if lattice[index1, index2] == 0 and decision < Y:
            ##### CO Arrives at the lattice #####
            O_indeces_list = [] 
            # Use helper function for CO neighbor finding
            neighbor_deltas_for_CO = get_neighbor_deltas(index1, index2, N_sites)
            
            for dr, dc in neighbor_deltas_for_CO:
                ni, nj = index1 + dr, index2 + dc
                if lattice[ni,nj] == 2: # If the neighbor is O
                    O_indeces_list.append((ni,nj))
            
            if len(O_indeces_list) == 0:
                # CO Adsorption
                lattice[index1,index2] = 1
            elif len(O_indeces_list) == 1:
                # CO2 Desorption
                lattice[index1,index2] = 0 # Target site becomes empty
                pair_to_remove = O_indeces_list[0]
                lattice[pair_to_remove[0], pair_to_remove[1]] = 0 # Neighboring O site becomes empty
            else: # len(O_indeces_list) > 1
                # CO2 Desorption
                lattice[index1,index2] = 0 # Target site becomes empty
                # Choose one O randomly from the list of O neighbors 
                chosen_idx_arr = rng.choice(len(O_indeces_list), size=1, replace=False)
                pair_to_remove = O_indeces_list[chosen_idx_arr[0]]
                lattice[pair_to_remove[0], pair_to_remove[1]] = 0

        elif lattice[index1, index2] == 0 and decision >= Y:
            ##### O2 arrives at the lattice #####
            site_O1 = (index1, index2) 
            
            potential_neighbor_deltas = get_neighbor_deltas(index1, index2, N_sites)
            
            if len(potential_neighbor_deltas) > 0: # If site_O1 has any neighbors
                # Randomly choose one potential neighbor delta
                chosen_delta_idx = rng.choice(len(potential_neighbor_deltas))
                dr_O2, dc_O2 = potential_neighbor_deltas[chosen_delta_idx]
                
                n_r_O2, n_c_O2 = index1 + dr_O2, index2 + dc_O2 # Coordinates of the randomly chosen neighbor
                
                # Check if THIS randomly chosen neighbor is empty
                if lattice[n_r_O2, n_c_O2] == 0:
                    site_O2 = (n_r_O2, n_c_O2)
                    sites_for_O_processing = [site_O1, site_O2] # The two chosen empty sites

                    for ads_pair in sites_for_O_processing: # ads_pair is a tuple (r,c)
                        CO_indeces_list2 = []
                        r_ads, c_ads = ads_pair[0], ads_pair[1]

                        # Use helper for CO reaction neighbor finding
                        neighbor_deltas_CO_reaction = get_neighbor_deltas(r_ads, c_ads, N_sites)

                        for dr_co, dc_co in neighbor_deltas_CO_reaction:
                            ni_co, nj_co = r_ads + dr_co, c_ads + dc_co
                            if lattice[ni_co, nj_co] == 1: # If it's CO
                                CO_indeces_list2.append((ni_co,nj_co))
                        
                        if len(CO_indeces_list2) == 0:
                            # Adsorb O
                            lattice[r_ads, c_ads] = 2
                        elif len(CO_indeces_list2) == 1:
                            # CO + O -> CO2 (desorption)
                            lattice[r_ads, c_ads] = 0 # Site where O was to adsorb becomes empty
                            co_to_remove = CO_indeces_list2[0]
                            lattice[co_to_remove[0], co_to_remove[1]] = 0 # CO neighbor site becomes empty
                        else: # len(CO_indeces_list2) > 1
                            # CO + O -> CO2 (desorption)
                            lattice[r_ads, c_ads] = 0 
                            # Choose one CO randomly (original user style)
                            chosen_co_idx_arr = rng.choice(len(CO_indeces_list2), size=1, replace=False)
                            co_to_remove = CO_indeces_list2[chosen_co_idx_arr[0]]
                            lattice[co_to_remove[0], co_to_remove[1]] = 0

        # CO Desorption 
        index1_ = rng.integers(0, N_sites)
        index2_ = rng.integers(0, N_sites)
        if lattice[index1_,index2_] == 1 and rng.random() < K:
            lattice[index1_,index2_] = 0
            
    # Measurement phase
    density_interval_sum = 0
    interval_length = int((N_sites**2))
    
    num_intervals = num_steps // interval_length
    density_intervals = np.zeros(num_intervals, dtype=float)

    for step in range(num_steps):
        index1 = rng.integers(0, N_sites)
        index2 = rng.integers(0, N_sites)
        decision = rng.random()

        if lattice[index1, index2] == 0 and decision < Y:
            ##### CO Arrives at the lattice #####
            O_indeces_list = []
            neighbor_deltas_for_CO = get_neighbor_deltas(index1, index2, N_sites)
            for dr, dc in neighbor_deltas_for_CO:
                ni, nj = index1 + dr, index2 + dc
                if lattice[ni,nj] == 2:
                    O_indeces_list.append((ni,nj))
            
            if len(O_indeces_list) == 0:
                lattice[index1,index2] = 1
            elif len(O_indeces_list) == 1:
                lattice[index1,index2] = 0 
                pair_to_remove = O_indeces_list[0]
                lattice[pair_to_remove[0], pair_to_remove[1]] = 0 
            else:
                lattice[index1,index2] = 0 
                chosen_idx_arr = rng.choice(len(O_indeces_list), size=1, replace=False)
                pair_to_remove = O_indeces_list[chosen_idx_arr[0]]
                lattice[pair_to_remove[0], pair_to_remove[1]] = 0

        elif lattice[index1, index2] == 0 and decision >= Y:
            ##### O2 arrives at the lattice#####
            site_O1 = (index1, index2)
            potential_neighbor_deltas = get_neighbor_deltas(index1, index2, N_sites)
            
            if len(potential_neighbor_deltas) > 0:
                chosen_delta_idx = rng.choice(len(potential_neighbor_deltas))
                dr_O2, dc_O2 = potential_neighbor_deltas[chosen_delta_idx]
                n_r_O2, n_c_O2 = index1 + dr_O2, index2 + dc_O2
                
                if lattice[n_r_O2, n_c_O2] == 0: # Check if the chosen neighbor is empty
                    site_O2 = (n_r_O2, n_c_O2)
                    sites_for_O_processing = [site_O1, site_O2]

                    for ads_pair in sites_for_O_processing:
                        CO_indeces_list2 = []
                        r_ads, c_ads = ads_pair[0], ads_pair[1]
                        neighbor_deltas_CO_reaction = get_neighbor_deltas(r_ads, c_ads, N_sites)

                        for dr_co, dc_co in neighbor_deltas_CO_reaction:
                            ni_co, nj_co = r_ads + dr_co, c_ads + dc_co
                            if lattice[ni_co, nj_co] == 1:
                                CO_indeces_list2.append((ni_co,nj_co))
                        
                        if len(CO_indeces_list2) == 0:
                            lattice[r_ads, c_ads] = 2
                        elif len(CO_indeces_list2) == 1:
                            lattice[r_ads, c_ads] = 0 
                            co_to_remove = CO_indeces_list2[0]
                            lattice[co_to_remove[0], co_to_remove[1]] = 0 
                        else: 
                            lattice[r_ads, c_ads] = 0 
                            chosen_co_idx_arr = rng.choice(len(CO_indeces_list2), size=1, replace=False)
                            co_to_remove = CO_indeces_list2[chosen_co_idx_arr[0]]
                            lattice[co_to_remove[0], co_to_remove[1]] = 0

        index1_ = rng.integers(0, N_sites)
        index2_ = rng.integers(0, N_sites)
        if lattice[index1_,index2_] == 1 and rng.random() < K:
            lattice[index1_,index2_] = 0

        # Density measurement
        co_sites_in_step = np.sum(lattice == 1) 
        density_interval_sum += co_sites_in_step 
        if (step + 1) % interval_length == 0:   
            avg_density_co_interval = density_interval_sum / (interval_length * (N_sites**2))
            density_intervals[step // interval_length] = avg_density_co_interval
            density_interval_sum = 0  # Reset for next interval

    return density_intervals

def run_simulation(N_sites,Y,K):
    """Wrapper function for parallel execution"""
    density_intervals = simulate_ZGB(N_sites,Y,K)
    return (N_sites, Y, K, density_intervals)

def save_density_intervals_csv(results, filename='density_intervals.csv'):
    """
    Save the density intervals for each simulation to a CSV file.
    
    Parameters:
    - results: List of simulation results (alpha, beta, J, density_intervals)
    - filename: Name of the output CSV file
    """
    with open(filename, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        for res in results:
            N_sites, Y, K, density_intervals = res
            row = [Y, K] + density_intervals.tolist()
            writer.writerow(row)

if __name__ == "__main__":
    K = 0.035 # Example K value
    Ns = [30,40,50,80] # Example N_sites values
    
    for N_sites in Ns:
        # Example Y values for different N_sites
        if N_sites == 20:
            Y = np.linspace(0.525,0.539, 40,endpoint=True)
        elif N_sites == 30:
            Y = np.linspace(0.534,0.539, 20,endpoint=True)
        elif N_sites == 40:
            Y = np.linspace(0.5351,0.540, 20,endpoint=True)
        elif N_sites == 50:
            Y = np.linspace(0.5352,0.541, 20,endpoint=True)
        elif N_sites == 80:
            Y = np.linspace(0.5265,0.5300, 20,endpoint=True)
            
        # Uncomment the following line for preliminary simulation    
        #Y = np.linspace(0.530,0.550, 20,endpoint=True) 
        results = Parallel(n_jobs=-1, verbose=10)(
            delayed(run_simulation)(N_sites,y,K)
            for y in tqdm(Y, desc="Running simulations")
        )
        
        save_density_intervals_csv(results, f'K0_035_Supplementary_ZGBScaled{N_sites}.csv') #### EXAMPLE FILENAME #####