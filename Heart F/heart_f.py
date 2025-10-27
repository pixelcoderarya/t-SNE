import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.manifold import TSNE

# ✅ Path to Heart F dataset
csv_path = r'C:\Users\sphsa\OneDrive\Desktop\t-SNE\Heart F\feature_f.csv'

# Show current working directory
print("Current working directory:", os.getcwd())

# Detect delimiter (; or ,)
print("Reading CSV...")
with open(csv_path, 'r', encoding='utf-8') as file:
    sample = file.read(2048)
delimiter = ';' if sample.count(';') > sample.count(',') else ','

# Load DataFrame
df = pd.read_csv(csv_path, delimiter=delimiter)
print("CSV loaded. Shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# Drop 'id' column if it exists
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)

# Encode categorical features
for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# Identify the target column
target_col = 'target' if 'target' in df.columns else df.columns[-1]
X = df.drop(target_col, axis=1)
y = df[target_col]

# Standardize features
print("Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Run t-SNE
print("Running t-SNE (this may take 10–30 seconds)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_scaled)

# Prepare t-SNE DataFrame
tsne_df = pd.DataFrame(X_tsne, columns=['TSNE1', 'TSNE2'])
tsne_df['Target'] = y

# Plotting
print("Creating plot...")
plt.figure(figsize=(10, 7))
sns.scatterplot(
    data=tsne_df,
    x='TSNE1',
    y='TSNE2',
    hue='Target',
    palette='coolwarm',
    alpha=0.7
)
plt.title('t-SNE Visualization of Heart F Dataset')
plt.legend(title='Target')
plt.tight_layout()

# Save and show the plot
output_file = 'heart_f_tsne_plot.png'
print(f"Saving plot to {output_file}...")
plt.savefig(output_file)
plt.show()

# Try to open file on Windows
try:
    os.startfile(output_file)
except Exception as e:
    print("Could not open file automatically:", e)

print("Script finished.")
