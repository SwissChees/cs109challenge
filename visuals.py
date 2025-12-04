import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

# Set the style for professional looking plots
sns.set_theme(style="whitegrid")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

def plot_shadow_gap():
    """
    Visual 1: The Shadow Gap
    Shows Real vs. Shadow Approval Rates side-by-side.
    """
    # Data from your results
    data = {
        'Race': ['White', 'Black / African American', '2+ Minority Races', 'Am. Indian / Alaska Native'],
        'Real Rate': [78.28, 62.94, 61.84, 62.11],
        'Shadow Rate': [75.26, 68.62, 68.67, 68.31]
    }
    df = pd.DataFrame(data)
    
    # Melt for seaborn
    df_melted = df.melt(id_vars='Race', var_name='Type', value_name='Approval Rate (%)')
    
    plt.figure(figsize=(10, 6))
    
    # Create Bar Plot
    ax = sns.barplot(
        data=df_melted, 
        x='Race', 
        y='Approval Rate (%)', 
        hue='Type',
        palette={'Real Rate': '#2c3e50', 'Shadow Rate': '#e74c3c'} # Navy Blue vs. Red
    )
    
    # Add annotations for the Gap
    # Calculate gap for Black applicants (Index 1)
    gap = 68.62 - 62.94
    # Draw arrow/text manually or just let the bars speak
    
    plt.title('The Shadow Gap: Real vs. Financial-Only Approval Rates', fontsize=16, fontweight='bold')
    plt.ylabel('Approval Rate (%)', fontsize=12)
    plt.xlabel('', fontsize=12)
    plt.legend(title=None)
    plt.ylim(0, 90)
    
    # Add gap text for Black applicants
    # Coordinates are approximate based on bar positions
    plt.text(1, 72, f"-{gap:.1f}% Gap", ha='center', color='#c0392b', fontweight='bold', fontsize=12)
    
    plt.tight_layout()
    plt.show()

def plot_signal_strength():
    """
    Visual 2: Signal Strength (Information Gain)
    Compares how predictive metrics are for White vs. Black applicants.
    """
    # Data from your entropy results
    metrics = ['HOEPA Status\n(High Cost Loan)', 'Debt-to-Income\nRatio']
    
    # Information Gain in bits
    ig_black = [0.75, 0.23] 
    ig_white = [0.55, 0.18]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    plt.figure(figsize=(10, 6))
    
    # Create grouped bars
    plt.bar(x - width/2, ig_white, width, label='White Applicants', color='#95a5a6') # Grey
    plt.bar(x + width/2, ig_black, width, label='Black Applicants', color='#8e44ad') # Purple
    
    plt.ylabel('Information Gain (Bits)', fontsize=12)
    plt.title('Differential Predictiveness: Who Faces a More Rigid Algorithm?', fontsize=16, fontweight='bold')
    plt.xticks(x, metrics, fontsize=12)
    plt.legend()
    
    # Add text labels on top
    for i, v in enumerate(ig_white):
        plt.text(i - width/2, v + 0.02, f"{v:.2f}", ha='center')
    for i, v in enumerate(ig_black):
        plt.text(i + width/2, v + 0.02, f"{v:.2f}", ha='center', fontweight='bold')
        
    plt.ylim(0, 0.9)
    plt.tight_layout()
    plt.show()

def plot_rigidity_concept():
    """
    Visual 3: Conceptual "Rigidity vs. Flexibility"
    Visualizes Prob(Approval) vs. Metric Score (e.g. DTI)
    """
    x = np.linspace(0, 10, 100)
    
    # Rigid Function (Step function-ish) - representing Minority experience
    # Sigmoid with very high slope
    y_rigid = 1 / (1 + np.exp(10 * (x - 5)))
    
    # Flexible Function (Smooth curve) - representing Majority experience
    # Sigmoid with low slope
    y_flexible = 1 / (1 + np.exp(1.5 * (x - 5)))
    
    plt.figure(figsize=(10, 6))
    
    plt.plot(x, y_rigid, label='Rigid System (High Info Gain)', color='#8e44ad', linewidth=4)
    plt.plot(x, y_flexible, label='Flexible System (Low Info Gain)', color='#95a5a6', linewidth=4, linestyle='--')
    
    plt.title('Conceptual Model: Rigidity vs. Discretion', fontsize=16, fontweight='bold')
    plt.xlabel('Financial Metric (e.g., Debt-to-Income)', fontsize=12)
    plt.ylabel('Probability of Approval', fontsize=12)
    
    # Remove ticks to make it purely conceptual
    plt.xticks([])
    plt.yticks([0, 0.5, 1], ['0%', '50%', '100%'])
    
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add annotation
    plt.annotate('Deterministic Cutoff', xy=(5, 0.5), xytext=(6.5, 0.8),
                 arrowprops=dict(facecolor='black', shrink=0.05))
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    print("Generating Visual 1: The Shadow Gap...")
    plot_shadow_gap()
    
    print("\nGenerating Visual 2: Signal Strength...")
    plot_signal_strength()
    
    print("\nGenerating Visual 3: Rigidity Concept...")
    plot_rigidity_concept()