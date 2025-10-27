import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.manifold import TSNE

# ✅ Correct file path
csv_path = r'C:\Users\sphsa\OneDrive\Desktop\t-SNE\Stokes\Strokes.csv'

# Show working directory
print("Current working directory:", os.getcwd())

# Auto-detect delimiter
print("Reading CSV...")
with open(csv_path, 'r', encoding='utf-8') as file:
    sample = file.read(2048)
delimiter = ';' if sample.count(';') > sample.count(',') else ','

# Load CSV
df = pd.read_csv(csv_path, delimiter=delimiter)
print("CSV loaded. Shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# Drop 'id' column if exists
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)

# Encode categorical features
for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# Identify target column
target_col = 'cardio' if 'cardio' in df.columns else df.columns[-1]

# Manually selected features with best cluster separation
selected_features = ['age', 'ap_hi', 'ap_lo', 'gluc']
X = df[selected_features]
y = df[target_col]

# Standardize
print("Scaling selected features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Run t-SNE
print("Running t-SNE (this may take 10–30 seconds)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_scaled)

# Build t-SNE DataFrame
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
    palette=['#39FF14', '#FF4500'],  # Neon green and orange-red
    alpha=0.7
)
plt.title('t-SNE: Selected Features of Strokes Dataset')
plt.legend(title='Cardio')
plt.tight_layout()

# Save & show
output_file = 'strokes_tsne_plot.png'
print(f"Saving plot to {output_file}...")
plt.savefig(output_file)
plt.show()

# Try opening the plot file (Windows only)
try:
    os.startfile(output_file)
except Exception as e:
    print("Could not open file automatically:", e)

print("Script finished.")
# The code for thet-SNE visualization of the Strokes dataset is complete.
# From this point, you can modify the selected features or parameters as needed.
# t-SNE is used here for dimensionality reduction and visualization of high-dimensional data for better cluster separation.
# But due to presence of too many features, it is advisable to select only those that contribute significantly to the target variable.
# For this reason the cluster is not very well separated.

# Note: For better separation, we might use lime or shap for feature importance analysis before selecting features.
