import numpy as np
import matplotlib.pyplot as plt

# 1. Load the dataset
data = np.load('training_data.npz')

# 2. Extract the Inputs (X) and Labels (Y)
X = data['x']
Y = data['y']

# 3. Check the shapes (Sanity Check)
print(f"Shape of X (Inputs): {X.shape}") # Should be (20000, 128)
print(f"Shape of Y (Labels): {Y.shape}") # Should be (20000, 128)

# 4. Visualize a single sample to see what the AI is "seeing"
# We take the first sample and only look at the Real part (first 64 values)
sample_idx = 0
plt.figure(figsize=(10, 5))
plt.plot(X[sample_idx, :64], label='Dirty LS Estimate (Input)', alpha=0.7)
plt.plot(Y[sample_idx, :64], label='Perfect Channel (Target)', linewidth=2)
plt.title(f"Sample {sample_idx}: Real Part of Channel")
plt.xlabel("Subcarrier Index")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True)
plt.show()