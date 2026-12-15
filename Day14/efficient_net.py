import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision
import torch.nn as nn
from torchvision.datasets import MNIST
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import transforms
from tqdm.auto import tqdm
from sklearn.model_selection import StratifiedShuffleSplit
import os
try:
  from torchinfo import summary
except:
#   pip install torchinfo
  from torchinfo import summary
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.random.manual_seed(42)
torch.cuda.manual_seed(42)

os.makedirs(name='data', exist_ok=True)

transform = transforms.Compose([
    transforms.PILToTensor(),
    transforms.ConvertImageDtype(torch.float32),
])

full_train_ds = MNIST(root='data/train',
                 train=True,
                 transform=transform,
                 target_transform=None,
                 download=True)

test_ds = MNIST(root='data/test',
                 train=False,
                 transform=transform,
                 target_transform=None,
                 download=True)


# Split the training data into training and validation sets
sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_indices, val_indices = next(sss.split(full_train_ds.data, full_train_ds.targets))

train_ds = torch.utils.data.Subset(full_train_ds, train_indices)
valid_ds = torch.utils.data.Subset(full_train_ds, val_indices)

len(train_ds), len(valid_ds), len(test_ds)

train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
valid_loader = DataLoader(valid_ds, batch_size=128, shuffle=False)
test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

class MBConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio=6):
        super().__init__()
        hidden_dim = in_channels * expand_ratio
        self.use_residual = (in_channels == out_channels and stride == 1)

        layers = []
        # Expansion
        if expand_ratio != 1:
            layers += [
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU()
            ]
        # Depthwise conv
        layers += [
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, 
                      padding=kernel_size // 2, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU()
        ]
        # Pointwise projection
        layers += [
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels)
        ]

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        if self.use_residual:
            return x + out
        else:
            return out
        
class EfficientNetB7(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.net = nn.Sequential(
            # Stem
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),

            # Block1
            MBConv(32, 16, kernel_size=3, stride=1, expand_ratio=1),

            # Block2
            MBConv(16, 24, kernel_size=3, stride=2),
            MBConv(24, 24, kernel_size=3, stride=1),

            # Block3
            MBConv(24, 40, kernel_size=5, stride=2),
            MBConv(40, 40, kernel_size=5, stride=1),

            # Block4
            MBConv(40, 80, kernel_size=3, stride=2),
            MBConv(80, 80, kernel_size=3, stride=1),
            MBConv(80, 80, kernel_size=3, stride=1),

            # Block5
            MBConv(80, 112, kernel_size=5, stride=1),
            MBConv(112, 112, kernel_size=5, stride=1),
            MBConv(112, 112, kernel_size=5, stride=1),

            # Block6
            MBConv(112, 192, kernel_size=5, stride=2),
            MBConv(192, 192, kernel_size=5, stride=1),
            MBConv(192, 192, kernel_size=5, stride=1),
            MBConv(192, 192, kernel_size=5, stride=1),

            # Block7
            MBConv(192, 320, kernel_size=3, stride=1),

            # Head
            nn.Conv2d(320, 1280, kernel_size=1, bias=False),
            nn.BatchNorm2d(1280),
            nn.SiLU(),

            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1280, num_classes)
        )

    def forward(self, x):
        return self.net(x)
    
model = EfficientNetB7(num_classes=10)
summary(model, input_size=(32, 1, 28, 28), 
        col_names=["input_size", "output_size", "num_params", "trainable"])

def train(model, loss_fn, optimizer, scheduler, train_loader, valid_loader, epochs):
  results = {'train_loss':[],
             'val_loss':[],
             'train_acc':[],
             'val_acc':[]}
  for epoch in range(epochs):
    train_loss = 0.0
    train_acc = 0
    for i, (X, y) in enumerate(tqdm(train_loader)):
      X, y = X.to(device), y.long().to(device)
      y_logits = model(X)
      loss = loss_fn(y_logits, y)
      optimizer.zero_grad()
      loss.backward()
      optimizer.step()
      train_loss += loss.item()
      train_acc += (y_logits.argmax(dim=1) == y).sum().item()

    if scheduler is not None:
      scheduler.step()

    with torch.inference_mode():
      val_loss = 0.0
      val_acc = 0
      for X, y in valid_loader:
        X, y = X.to(device), y.long().to(device)
        y_logits = model(X)
        loss = loss_fn(y_logits, y)

        val_loss += loss.item()
        val_acc += (y_logits.argmax(dim=1) == y).sum().item()

    train_loss /= len(train_loader)
    val_loss /= len(valid_loader)
    train_acc /= (len(train_loader.dataset))
    val_acc /= (len(valid_loader.dataset))

    results['train_loss'].append(train_loss)
    results['val_loss'].append(val_loss)
    results['train_acc'].append(train_acc)
    results['val_acc'].append(val_acc)

    print(f'[INFO] - Epoch: {epoch} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')
  return results

my_effi = EfficientNetB7().to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params=my_effi.parameters(), lr=1e-2, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=0.9)

results = train(my_effi, loss_fn, optimizer, scheduler, train_loader, valid_loader, epochs=3)

def test(model, loss_fn, test_loader):
  model.eval()
  with torch.inference_mode():
    test_loss = 0.0
    test_acc = 0
    for X, y in test_loader:
      X, y = X.to(device), y.to(device)
      y_logits = model(X)
      loss = loss_fn(y_logits, y)
      test_loss += loss.item()
      test_acc += (y_logits.argmax(dim=1) == y).sum().item()

  test_acc /= len(test_loader.dataset)
  test_loss /= len(test_loader)

  print(f'[INFO] - Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc:.4f}')
  return {'test_loss':test_loss,
          'test_acc': test_acc}

test_results = test(my_effi, loss_fn, test_loader)

def plot_results(results):
  fig, ax = plt.subplots(1, 2, figsize=(10, 5))
  ax[0].plot(results['train_loss'], label='Train Loss')
  ax[0].plot(results['val_loss'], label='Val Loss')
  ax[1].plot(results['train_acc'], label='Train Acc')
  ax[1].plot(results['val_acc'], label='Val Acc')

  for i in range(2):
    ax[i].set_xlabel('Epochs')
    ax[i].legend()
    ax[i].grid(True)
  plt.show()

plot_results(results)