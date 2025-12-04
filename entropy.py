import pandas as pd
import numpy as np
import time

# --- CONFIGURATION ---
FILE_PATH = '2024_public_lar_csv.csv'
CHUNK_SIZE = 500_000

# Efficient Data Types
dtypes = {
    'derived_race': 'category',
    'action_taken': 'int8', 
    # Financial columns removed from dtypes to allow safe cleaning of "Exempt"
    'hoepa_status': 'category',
    'debt_to_income_ratio': 'category',
    'derived_sex': 'category'
}

# --- HELPER FUNCTIONS ---

def get_bin_edges(filepath, column, q=5):
    """
    Reads a sample to determine global quantile bins.
    """
    print(f"Sampling {filepath} to determine bin edges for '{column}'...")
    sample = pd.read_csv(filepath, usecols=[column], dtype=dtypes, nrows=1_000_000)
    sample[column] = pd.to_numeric(sample[column], errors='coerce')
    sample = sample.dropna()
    _, bins = pd.qcut(sample[column], q=q, retbins=True, duplicates='drop')
    bins[0] = -np.inf
    bins[-1] = np.inf
    return bins

def process_chunk(chunk, income_bins, loan_bins):
    """
    Cleans, filters, and bins a single chunk.
    """
    # 1. Clean Numeric Columns
    for col in ['income', 'loan_amount']:
        chunk[col] = pd.to_numeric(chunk[col], errors='coerce')
    
    # 2. Filter for Approved/Denied
    chunk = chunk[chunk['action_taken'].isin([1, 3])].copy()
    chunk['approved'] = (chunk['action_taken'] == 1).astype(int)
    
    # 3. Apply Global Bins
    chunk['income_bin'] = pd.cut(chunk['income'], bins=income_bins)
    chunk['loan_amount_bin'] = pd.cut(chunk['loan_amount'], bins=loan_bins)
    
    return chunk

def calculate_entropy(prob_series):
    """Calculates H(p) = -sum(p * log2(p))"""
    # Filter out 0s to avoid log(0)
    prob_series = prob_series[prob_series > 0]
    return -np.sum(prob_series * np.log2(prob_series))

# --- MAIN ANALYSIS ---

def run_stratified_analysis():
    start_time = time.time()
    
    # 1. Get Global Bin Edges
    income_bins = get_bin_edges(FILE_PATH, 'income')
    loan_bins = get_bin_edges(FILE_PATH, 'loan_amount')
    
    # 2. Initialize Aggregators
    # We need to count outcomes for every combination of (Race, Feature, Feature_Value, Approval)
    # We will store these as lists of DataFrames and concat them at the end
    partial_results = []
    
    metrics_to_test = ['hoepa_status', 'debt_to_income_ratio', 'income_bin', 'loan_amount_bin']
    
    # 3. Process File in Chunks
    print(f"\nProcessing full dataset in chunks of {CHUNK_SIZE}...")
    
    # We need to load all metrics plus race and outcome
    cols_to_use = list(dtypes.keys()) + ['income', 'loan_amount']
    
    chunk_iterator = pd.read_csv(FILE_PATH, usecols=cols_to_use, dtype=dtypes, chunksize=CHUNK_SIZE)
    
    for i, chunk in enumerate(chunk_iterator):
        df = process_chunk(chunk, income_bins, loan_bins)
        
        # For each metric, group by [Race, Metric_Value, Approval] and count
        for metric in metrics_to_test:
            # Groupby returns a Series with MultiIndex
            counts = df.groupby(['derived_race', metric, 'approved'], observed=True).size()
            
            # Convert to DataFrame for easier storage
            counts_df = counts.reset_index(name='count')
            counts_df['metric_name'] = metric # Tag which metric this is
            counts_df.rename(columns={metric: 'metric_value'}, inplace=True)
            
            partial_results.append(counts_df)
            
        print(f"  Processed chunk {i+1}...")

    # 4. Aggregate Results
    print("\nAggregating and Calculating Entropy...")
    # Combine all chunk results into one big table
    full_data = pd.concat(partial_results)
    
    # Sum counts across all chunks
    # Result: Unique rows for (Race, Metric_Name, Metric_Value, Approved) with total counts
    total_counts = full_data.groupby(['derived_race', 'metric_name', 'metric_value', 'approved'], observed=True)['count'].sum().reset_index()
    
    # 5. Calculate Information Gain per Race
    # Get list of major races (e.g., > 10,000 applicants total) to avoid noisy small groups
    race_totals = total_counts.groupby('derived_race')['count'].sum()
    major_races = race_totals[race_totals > 10000].index.tolist()
    
    final_output = []
    
    for race in major_races:
        race_data = total_counts[total_counts['derived_race'] == race].copy()
        
        # A. Calculate Base Entropy H(Y) for this Race
        # Sum counts for Approved (1) vs Denied (0) regardless of metric
        # (We pick one metric arbitrarily to get the total approved/denied counts for the race)
        one_metric_data = race_data[race_data['metric_name'] == 'income_bin']
        approval_counts = one_metric_data.groupby('approved')['count'].sum()
        base_probs = approval_counts / approval_counts.sum()
        base_entropy = calculate_entropy(base_probs)
        
        # B. Calculate Conditional Entropy H(Y|X) for each Metric
        for metric in metrics_to_test:
            metric_data = race_data[race_data['metric_name'] == metric].copy()
            
            # Calculate P(X=x) aka Probability of having a specific metric value (e.g., High Income)
            # Group by metric_value to get total people in that bucket
            bucket_totals = metric_data.groupby('metric_value')['count'].sum()
            total_people = bucket_totals.sum()
            p_x = bucket_totals / total_people
            
            # Calculate H(Y|X=x) aka Entropy inside that bucket
            # We need p(Approved|Bucket)
            # Pivot to get columns for Approved/Denied counts
            pivot = metric_data.pivot(index='metric_value', columns='approved', values='count').fillna(0)
            # Normalize rows to get probabilities
            probs = pivot.div(pivot.sum(axis=1), axis=0)
            
            # Calculate entropy for each row (bucket)
            # H(p) = - (p * log2(p) + (1-p) * log2(1-p))
            entropies = probs.apply(lambda row: calculate_entropy(row), axis=1)
            
            # Conditional Entropy is the weighted sum
            # H(Y|X) = sum( P(X=x) * H(Y|X=x) )
            cond_entropy = (p_x * entropies).sum()
            
            info_gain = base_entropy - cond_entropy
            
            final_output.append({
                'Race': race,
                'Metric': metric,
                'Info Gain': info_gain
            })

    # 6. Display Pivot Table
    results_df = pd.DataFrame(final_output)
    pivot_table = results_df.pivot(index='Metric', columns='Race', values='Info Gain')
    
    print("\n--- Comparative Signal Strength (Information Gain in Bits) ---")
    print(pivot_table.to_string(float_format="%.4f"))
    print(f"\nTotal execution time: {time.time() - start_time:.2f} seconds")

if __name__ == "__main__":
    run_stratified_analysis()