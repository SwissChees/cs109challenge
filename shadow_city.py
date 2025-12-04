import pandas as pd
import numpy as np
import time

# --- CONFIGURATION ---
FILE_PATH = '2024_public_lar_csv.csv'
CHUNK_SIZE = 500_000

# CORRECTED DTYPES: Removed strict floats to handle "Exempt" values safely
dtypes = {
    'derived_race': 'category',
    'action_taken': 'int8', 
    # 'income': 'float32',       <-- Removed to allow text parsing first
    # 'loan_amount': 'float32',  <-- Removed
    # 'property_value': 'float32', <-- Removed
    'debt_to_income_ratio': 'category'
}

# --- HELPER FUNCTIONS ---

def get_bin_edges(filepath, column, q=5):
    """
    Reads a sample to determine global quantile bins.
    Handles 'Exempt' values by coercing errors.
    """
    print(f"Sampling {filepath} to determine bin edges for '{column}'...")
    
    # Read sample (pandas will infer type as object/string if 'Exempt' exists)
    sample = pd.read_csv(filepath, usecols=[column], dtype=dtypes, nrows=1_000_000)
    
    # Force conversion to numeric, turning 'Exempt' into NaN
    sample[column] = pd.to_numeric(sample[column], errors='coerce')
    
    # Remove rows that didn't have valid numbers
    sample = sample.dropna()
    
    _, bins = pd.qcut(sample[column], q=q, retbins=True, duplicates='drop')
    bins[0] = -np.inf
    bins[-1] = np.inf
    return bins

def process_chunk_for_shadow_model(chunk, income_bins, loan_bins, property_bins):
    """
    Cleans and bins a chunk.
    """
    # 1. Clean Financial Columns (Handle 'Exempt')
    cols_to_clean = ['income', 'loan_amount', 'property_value']
    for col in cols_to_clean:
        chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
    
    # Drop rows where essential financial info is missing or Exempt
    chunk = chunk.dropna(subset=cols_to_clean)

    # 2. Filter for Approved/Denied
    chunk = chunk[chunk['action_taken'].isin([1, 3])].copy()
    chunk['approved'] = (chunk['action_taken'] == 1).astype(int)
    
    # 3. Apply Global Bins
    chunk['income_bin'] = pd.cut(chunk['income'], bins=income_bins)
    chunk['loan_amount_bin'] = pd.cut(chunk['loan_amount'], bins=loan_bins)
    chunk['property_value_bin'] = pd.cut(chunk['property_value'], bins=property_bins)
    
    return chunk

# --- MAIN SIMULATION ---

def run_shadow_city_simulation():
    start_time = time.time()
    
    # 1. Get Global Bin Edges (Pass 1)
    income_bins = get_bin_edges(FILE_PATH, 'income')
    loan_bins = get_bin_edges(FILE_PATH, 'loan_amount')
    property_bins = get_bin_edges(FILE_PATH, 'property_value')
    
    # 2. Build the "Shadow Logic" Probability Table (Pass 2)
    print("\nBuilding the Shadow Model (Aggregating Probabilities)...")
    
    numerator_counts = {}   # (Inc, Loan, Prop, DTI) -> Approved Count
    denominator_counts = {} # (Inc, Loan, Prop, DTI) -> Total Count
    
    # Columns to load (manually list them since we removed some from dtypes)
    cols_to_use = list(dtypes.keys()) + ['income', 'loan_amount', 'property_value']
    
    chunk_iterator = pd.read_csv(FILE_PATH, usecols=cols_to_use, dtype=dtypes, chunksize=CHUNK_SIZE)
    
    for i, chunk in enumerate(chunk_iterator):
        df = process_chunk_for_shadow_model(chunk, income_bins, loan_bins, property_bins)
        
        # Group by the "Financial" variables only
        group_cols = ['income_bin', 'loan_amount_bin', 'property_value_bin', 'debt_to_income_ratio']
        
        chunk_sums = df.groupby(group_cols, observed=True)['approved'].agg(['sum', 'count'])
        
        for index, row in chunk_sums.iterrows():
            numerator_counts[index] = numerator_counts.get(index, 0) + row['sum']
            denominator_counts[index] = denominator_counts.get(index, 0) + row['count']
            
        print(f"  Processed chunk {i+1} for model building...")

    # 3. Calculate Shadow Probabilities
    shadow_prob_map = {}
    for profile, total_count in denominator_counts.items():
        if total_count > 0:
            shadow_prob_map[profile] = numerator_counts.get(profile, 0) / total_count
        else:
            shadow_prob_map[profile] = 0.0

    print(f"Shadow Model Built. Defined {len(shadow_prob_map)} unique financial profiles.")

    # 4. Run the Simulation (Pass 3)
    print("\nRunning Simulation: Re-rolling loan decisions...")
    
    real_approval_counts = {}   
    shadow_approval_counts = {} 
    total_counts_by_race = {}   
    
    chunk_iterator = pd.read_csv(FILE_PATH, usecols=cols_to_use, dtype=dtypes, chunksize=CHUNK_SIZE)
    
    for i, chunk in enumerate(chunk_iterator):
        df = process_chunk_for_shadow_model(chunk, income_bins, loan_bins, property_bins)
        
        # Map profiles to probabilities
        profiles = zip(df['income_bin'], df['loan_amount_bin'], df['property_value_bin'], df['debt_to_income_ratio'])
        probs = np.array([shadow_prob_map.get(p, 0.0) for p in profiles])
        
        # The Generative Step
        random_rolls = np.random.rand(len(df))
        df['shadow_approval'] = (random_rolls < probs).astype(int)
        
        # Aggregate results by Race
        chunk_results = df.groupby('derived_race', observed=True)[['approved', 'shadow_approval']].agg(['sum', 'count'])
        
        for race, row in chunk_results.iterrows():
            real_approval_counts[race] = real_approval_counts.get(race, 0) + row['approved']['sum']
            shadow_approval_counts[race] = shadow_approval_counts.get(race, 0) + row['shadow_approval']['sum']
            total_counts_by_race[race] = total_counts_by_race.get(race, 0) + row['approved']['count']
            
        print(f"  Processed chunk {i+1} for simulation...")

    # 5. Final Analysis & Display
    print("\n--- Final Results: The Shadow City ---")
    print(f"{'Race':<30} | {'Real Rate':<10} | {'Shadow Rate':<10} | {'Gap'}")
    print("-" * 65)
    
    for race in total_counts_by_race:
        total = total_counts_by_race[race]
        if total == 0: continue
        
        real_rate = real_approval_counts.get(race, 0) / total
        shadow_rate = shadow_approval_counts.get(race, 0) / total
        gap = real_rate - shadow_rate
        
        print(f"{race:<30} | {real_rate:.2%}     | {shadow_rate:.2%}     | {gap:+.2%}")

    print(f"\nTotal execution time: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    run_shadow_city_simulation()