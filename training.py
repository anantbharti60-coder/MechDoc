import torch


def train_one_epoch(model, loader, loss_function, optimizer, device):
    """Train the model for one pass over the data. Returns the average loss."""
    model.train()
    total_loss = 0

    for windows, labels in loader:
        windows = windows.to(device)
        labels = labels.to(device)

        scores = model(windows)                   # 1. predict
        loss = loss_function(scores, labels)      # 2. how wrong?

        optimizer.zero_grad()                     # 3. clear old gradients
        loss.backward()                           # 4. compute new gradients
        optimizer.step()                          # 5. nudge the weights

        total_loss = total_loss + loss.item()

    average_loss = total_loss / len(loader)
    return average_loss


def evaluate(model, loader, device):
    """Return the fraction of windows the model classifies correctly."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for windows, labels in loader:
            windows = windows.to(device)
            labels = labels.to(device)

            scores = model(windows)
            predictions = scores.argmax(dim=1)

            correct = correct + (predictions == labels).sum().item()
            total = total + len(labels)

    accuracy = correct / total
    return accuracy