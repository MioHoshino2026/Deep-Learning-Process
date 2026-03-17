import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim

class XORNet(nn.Module):
    def __init__(self):
        super(XORNet, self).__init__()
        self.fc1 = nn.Linear(2,3)
        self.fc2 = nn.Linear(3,1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.sigmoid(self.fc1(x))
        x = self.sigmoid(self.fc2(x))
        return x
    
if __name__ == "__main__":
    X = torch.tensor([[0,0],[0,1],[1,0],[1,1]], dtype=torch.float32)
    Y = torch.tensor([[1],[0],[0],[1]], dtype=torch.float32)

    model = XORNet()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr = 0.1)

    epochs = 10000
    losses = []

    for epoch in range(epochs):
        outputs = model(X)
        loss = criterion(outputs, Y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if epoch % 1000 == 0:
            print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

    print("\nResults:")
    print(outputs.detach().numpy().round(2))

    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Over Time")
    plt.show()
