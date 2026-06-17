import json
import numpy as np

# Load the embeddings
with open('gita_embeddings.json', 'r') as f:
    laws = json.load(f)

# Extract embeddings and compute dot product (assuming vectors are already normalized)
embeddings = np.array([law['embedding'] for law in laws])
similarity_matrix = np.dot(embeddings, embeddings.T)

# Remove the heavy embeddings from the output to save file size
for law in laws:
    del law['embedding']

# Create a final payload
output_data = {
    "nodes": laws,
    "matrix": similarity_matrix.tolist()
}

with open('gita_network_data.json', 'w') as f:
    json.dump(output_data, f, separators=(',', ':'))

print("Pre-computed matrix saved successfully.")