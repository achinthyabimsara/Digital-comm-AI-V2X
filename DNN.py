import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 1. Load the dataset
data = np.load('training_data.npz')
X = data['x']
Y = data['y']

# 2. Split into Training and Validation sets (80% train, 20% test)
X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)

# 3. Build the Denoising Autoencoder Model
# We use 'Dense' layers because we are working with vectors of 128 features
model = models.Sequential([
    # Input Layer (128 units: 64 Real + 64 Imaginary)
    layers.Input(shape=(128,)),
    
    # Encoder Section
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(), # Helps training stability
    layers.Dense(128, activation='relu'),
    
    # Bottleneck (The core representation)
    layers.Dense(64, activation='relu'),
    
    # Decoder Section
    layers.Dense(128, activation='relu'),
    layers.Dense(256, activation='relu'),
    
    # Output Layer (128 units, Linear activation for regression)
    layers.Dense(128, activation='linear')
])

# 4. Compile the Model
# We use 'mse' (Mean Square Error) because we are predicting exact values, not categories
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

model.summary() # Show the architecture in the console

# 5. Train the Model
print("\nStarting Training...")
history = model.fit(
    X_train, Y_train,
    epochs=50,             # Number of times to see the whole dataset
    batch_size=32,         # Number of samples per update
    validation_data=(X_val, Y_val),
    verbose=1
)

# 6. Save the trained model
model.save('ofdm_ai_model.h5')
print("\nModel saved as 'ofdm_ai_model.h5'")

# 7. Plot Training Progress
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], label='Train Loss (MSE)')
plt.plot(history.history['val_loss'], label='Val Loss (MSE)')
plt.title('Model Training Progress')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()
