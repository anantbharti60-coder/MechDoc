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

def coral_loss(source_features, target_features):
    # d = how many features each window has (100 for WDCNN)
    d = source_features.size(1)

    # covariance of the source features
    source_centered = source_features - source_features.mean(dim=0, keepdim=True)
    source_cov = source_centered.T @ source_centered / (source_features.size(0) - 1)

    # covariance of the target features
    target_centered = target_features - target_features.mean(dim=0, keepdim=True)
    target_cov = target_centered.T @ target_centered / (target_features.size(0) - 1)

    # squared difference of the two covariance matrices, scaled as in the paper
    difference = source_cov - target_cov
    return (difference ** 2).sum() / (4 * d * d)

def train_one_epoch_coral(model, source_loader, target_loader,
                          loss_function, optimizer, coral_weight, device):
    model.train()
    target_iterator = iter(target_loader)

    for source_windows, source_labels in source_loader:
        # grab one unlabelled target batch; start over if we run out
        try:
            target_batch = next(target_iterator)
        except StopIteration:
            target_iterator = iter(target_loader)
            target_batch = next(target_iterator)
        target_windows = target_batch[0]

        source_windows = source_windows.to(device)
        source_labels = source_labels.to(device)
        target_windows = target_windows.to(device)

        # both batches go through the same model
        source_features, source_scores = model.forward_with_features(source_windows)
        target_features, _ = model.forward_with_features(target_windows)

        # loss 1: did it get the source labels right?
        class_loss = loss_function(source_scores, source_labels)
        # loss 2: do the two feature clouds have the same shape?
        shape_loss = coral_loss(source_features, target_features)

        total_loss = class_loss + coral_weight * shape_loss

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

    return class_loss.item(), shape_loss.item()