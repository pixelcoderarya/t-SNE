import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.manifold import TSNE

print("Reading CSV...")
df = pd.read_csv('Strokes.csv', delimiter=';')

print("CSV loaded. Shape:", df.shape)
print("Missing values:\n", df.isnull().sum())

# Drop the 'id' column
if 'id' in df.columns:
    df.drop('id', axis=1, inplace=True)

# Encode object (categorical) columns
for col in df.select_dtypes(include='object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# Separate features and target
X = df.drop('cardio', axis=1)
y = df['cardio']

# Standardize
print("Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Run t-SNE
print("Running t-SNE (this may take 10-30 seconds)...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X_scaled)

# Create t-SNE dataframe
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
plt.title('t-SNE Visualization of Stroke Dataset')
plt.legend(title='Cardio')
plt.tight_layout()

# Save the figure
print("Saving plot to tsne_plot.png...")
plt.savefig('tsne_plot.png')

# Show the plot
plt.show()

# Try to open the file automatically (Windows only)
try:
    os.startfile('tsne_plot.png')
except Exception as e:
    print("Could not open file automatically:", e)

print("Script finished.")
