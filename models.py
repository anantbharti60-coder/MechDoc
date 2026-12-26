import torch.nn as nn


class WDCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        # Block 1: the WIDE first layer. Each filter sees 64 samples (about 5 ms)
        self.block1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=16, kernel_size=64, stride=16, padding=24),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )

        # Blocks 2–5: small filters (3 samples) that combine patterns
        self.block2 = nn.Sequential(
            nn.Conv1d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.block3 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.block4 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.block5 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=64, kernel_size=3, padding=0),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )

        # Classifier: flatten → 100 neurons → class scores
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=64 * 3, out_features=100),
            nn.BatchNorm1d(100),
            nn.ReLU(),
            nn.Linear(in_features=100, out_features=num_classes),
        )

    def forward(self, x):          # x: (batch, 1, 2048)
        x = self.block1(x)         # → (batch, 16, 64)
        x = self.block2(x)         # → (batch, 32, 32)
        x = self.block3(x)         # → (batch, 64, 16)
        x = self.block4(x)         # → (batch, 64, 8)
        x = self.block5(x)         # → (batch, 64, 3)
        x = self.classifier(x)     # → (batch, num_classes)
        return x
    def forward_with_features(self, x):
        """Same as forward, but also returns the 100 features before the last layer (for CORAL)."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)                 # → (batch, 64, 3)

        # run the classifier step by step, so we can stop just before the last layer
        x = self.classifier[0](x)          # Flatten     → (batch, 192)
        x = self.classifier[1](x)          # Linear      → (batch, 100)
        x = self.classifier[2](x)          # BatchNorm   → (batch, 100)
        features = self.classifier[3](x)   # ReLU        → (batch, 100)  ← CORAL uses these

        scores = self.classifier[4](features)   # last Linear → (batch, num_classes)
        return features, scores