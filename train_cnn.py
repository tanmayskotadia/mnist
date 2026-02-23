import numpy as np
import pandas as pd
from cnn_model import LeNetScratch

print("Loading MNIST dataset...")

data = pd.read_csv("train.csv").values

X = data[:, 1:]
y = data[:, 0]

X = X.reshape(-1, 1, 28, 28).astype(np.float32) / 255.0

print("Dataset Loaded:", X.shape)

model = LeNetScratch(num_classes=10)

epochs = 3
batch_size = 64
lr = 0.01

for epoch in range(epochs):
    print(f"\nEpoch {epoch+1}/{epochs}")

    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]

    total_loss = 0

    for i in range(0, len(X), batch_size):
        xb = X[i:i+batch_size]
        yb = y[i:i+batch_size]

        logits, loss = model.forward(xb, yb)
        model.backward()
        model.update(lr)

        total_loss += loss

    avg_loss = total_loss / (len(X) // batch_size)
    print("Loss:", avg_loss)

print("\nTraining Complete. Saving Weights...")

model.save("cnn_mnist_weights.npz")

print("Weights saved as cnn_mnist_weights.npz")