from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


class Recording_Dataset(Dataset):
    def __init__(self, x, y) -> None:
        # Convert inputs to torch tensors with float32 precision.
        # This avoids dtype mismatches (NumPy float64 vs PyTorch float32)
        # and ensures compatibility with GPU-accelerated operations.
        self.x = torch.from_numpy(x).float()
        self.y = torch.from_numpy(y).float()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def loader(train_dataset, test_dataset, batch_size: int):
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


# ==========================================================================
#                   Training and Evaluation Functions
# ==========================================================================


def train_model(
    model: torch.nn.Module,
    train_loader,
    test_loader,
    optimizer,
    loss_fn,
    epochs: int,
    device: torch.device,
) -> None:
    """Train and validate a model."""

    for epoch in range(epochs):

        print(f"\nEpoch {epoch + 1}/{epochs}")

        train_one_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            loss_function=loss_fn,
            epoch=epoch,
            device=device,
        )

        validate_one_epoch(
            model=model, test_loader=test_loader, loss_function=loss_fn, device=device
        )

        # print(f"Train Loss : {train_loss} | " f"Validation Loss : {validation_loss}")


def evaluate_model(
    model: torch.nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    loss_fn,
    device: torch.device,
):

    model.eval()

    with torch.no_grad():

        x_test = torch.from_numpy(x_test).float().to(device)
        y_test = torch.from_numpy(y_test).float().to(device)

        prediction = model(x_test)

        loss = loss_fn(prediction, y_test)

    return prediction, loss


def train_one_epoch(
    model: nn.Module,
    train_loader,
    loss_function,
    epoch,
    optimizer,
    device: torch.device,
):
    model.train(True)
    print(f"Epoch: {epoch + 1}")
    running_loss = 0.0

    for batch_index, batch in enumerate(train_loader):
        x_batch, y_batch = batch[0].to(device), batch[1].to(device)

        output = model(x_batch)
        loss = loss_function(output, y_batch)
        running_loss += loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch_index % 100 == 99:  # print every 100 batch
            avg_loss_across_batches = running_loss / 100
            print(
                "Training Batch {}, Loss: {:.3f}".format(
                    batch_index + 1, avg_loss_across_batches
                )
            )
            running_loss = 0.0

    print()


def validate_one_epoch(model, test_loader, loss_function, device: torch.device):
    model.train(False)
    running_loss = 0.0

    for _, batch in enumerate(test_loader):
        x_batch, y_batch = batch[0].to(device), batch[1].to(device)

        with torch.no_grad():
            output = model(x_batch)
            loss = loss_function(output, y_batch)
            running_loss += loss

    avg_loss_across_batches = running_loss / len(test_loader)

    # print('Val Loss: (0:3f)'.format(avg_loss_across_batches))
    print(f"Val Loss: {avg_loss_across_batches.item()}")
