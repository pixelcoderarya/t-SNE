import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.manifold import TSNE

# ✅ Path to Arthymia dataset
csv_path = r'C:\Users\sphsa\OneDrive\Desktop\t-SNE\Arthymia\Arrthymia.csv'

# Show current working directory
print("Current working directory:", os.getcwd())

# Detect delimiter
print("Reading CSV...")
with open(csv_path, 'r', encoding='utf-8') as file:
    sample = file.read(2048)
delimiter = ';' if sample.count(';') > sample.count(',') else ','

# Load the dataset
df = pd.read_csv(csv_path, delimiter=delimiter)
print("CSV loaded. Shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# Drop 'id' column if present
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)

# Encode categorical columns
for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# Define features and target
target_col = 'target' if 'target' in df.columns else df.columns[-1]
X = df.drop(target_col, axis=1)
y = df[target_col]

# Show class distribution
print("Class distribution:")
print(y.value_counts())

# Standardize features
print("Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Run t-SNE
print("Running t-SNE (this may take 10–30 seconds)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_scaled)

# Create DataFrame for plotting
tsne_df = pd.DataFrame(X_tsne, columns=['TSNE1', 'TSNE2'])
tsne_df['Target'] = y

# Define custom bright palette for 4 classes
custom_palette = {
    0: '#3b4cc0',        # cool blue
    1: '#b40426',        # deep red
    2: '#ff9900',        # bright orange
    3: '#a3f700'         # neon green/yellow-green
}

# Plotting
print("Creating plot...")
plt.figure(figsize=(10, 7))
sns.scatterplot(
    data=tsne_df,
    x='TSNE1',
    y='TSNE2',
    hue='Target',
    palette=custom_palette,
    alpha=0.75,
    s=70
)
plt.title('t-SNE Visualization of Arrthymia Dataset')
plt.legend(title='Target', loc='best')
plt.tight_layout()

# Save plot
output_file = 'arrthymia_tsne_plot.png'
print(f"Saving plot to {output_file}...")
plt.savefig(output_file)
plt.show()

# Try opening the image (Windows)
try:
    os.startfile(output_file)
except Exception as e:
    print("Could not open file automatically:", e)

print("Script finished.")
