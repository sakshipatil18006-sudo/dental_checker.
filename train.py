import os
import argparse
import numpy as np
import random

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
except Exception:
    torch = None

"""
Training script for panoramic X-ray segmentation using an improved U-Net.

Usage:
    python train.py --epochs 30 --batch-size 8 --lr 1e-3 --features 64

Notes:
- Expects preprocessed numpy arrays in ./preprocessed/ named X_train.npy, y_train.npy, X_val.npy, y_val.npy
- If those files are missing, it will try to import `preprocessdata` and run preprocessing.
- Requires PyTorch installed to run.
"""


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ImprovedUNet(nn.Module):
    """Deeper U-Net with batch norm and dropout for better accuracy."""
    def __init__(self, in_channels=3, out_channels=3, features=64, dropout=0.1):
        super().__init__()
        # Encoder
        self.enc1 = ConvBlock(in_channels, features, dropout=0.0)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = ConvBlock(features, features * 2, dropout=dropout)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = ConvBlock(features * 2, features * 4, dropout=dropout)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = ConvBlock(features * 4, features * 8, dropout=dropout)
        self.pool4 = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = ConvBlock(features * 8, features * 16, dropout=dropout)

        # Decoder
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(features * 16, features * 8, dropout=dropout)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(features * 8, features * 4, dropout=dropout)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(features * 4, features * 2, dropout=dropout)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(features * 2, features, dropout=dropout)

        self.outc = nn.Conv2d(features, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        # Bottleneck
        b = self.bottleneck(self.pool4(e4))
        # Decoder
        d4 = self.upconv4(b)
        d4 = self._match_and_cat(d4, e4)
        d4 = self.dec4(d4)
        d3 = self.upconv3(d4)
        d3 = self._match_and_cat(d3, e3)
        d3 = self.dec3(d3)
        d2 = self.upconv2(d3)
        d2 = self._match_and_cat(d2, e2)
        d2 = self.dec2(d2)
        d1 = self.upconv1(d2)
        d1 = self._match_and_cat(d1, e1)
        d1 = self.dec1(d1)
        return self.outc(d1)

    def _match_and_cat(self, upsampled, skip):
        """Resize upsampled feature map to match skip connection spatial size."""
        if upsampled.shape[2:] != skip.shape[2:]:
            upsampled = nn.functional.interpolate(
                upsampled, size=skip.shape[2:], mode='bilinear', align_corners=False
            )
        return torch.cat([upsampled, skip], dim=1)


class SegmentationDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, augment=False):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        if self.augment:
            x, y = self._augment(x, y)
        x = np.transpose(x, (2, 0, 1))
        return torch.from_numpy(x), torch.from_numpy(y)

    def _augment(self, x, y):
        # Horizontal flip
        if random.random() > 0.5:
            x = np.fliplr(x).copy()
            y = np.fliplr(y).copy()
        # Random brightness / contrast shift
        if random.random() > 0.5:
            alpha = random.uniform(0.9, 1.1)
            beta = random.uniform(-0.05, 0.05)
            x = np.clip(x * alpha + beta, 0.0, 1.0)
        # Random rotation (0, 90, 180, 270)
        if random.random() > 0.7:
            k = random.choice([1, 2, 3])
            x = np.rot90(x, k).copy()
            y = np.rot90(y, k).copy()
        return x, y


def dice_coefficient(pred, target, num_classes=3, smooth=1e-6):
    dice_scores = []
    pred = torch.argmax(pred, dim=1)
    for c in range(num_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_scores.append(dice.item())
    return np.mean(dice_scores)


def load_preprocessed(pre_dir: str):
    paths = {
        'X_train': os.path.join(pre_dir, 'X_train.npy'),
        'X_val': os.path.join(pre_dir, 'X_val.npy'),
        'y_train': os.path.join(pre_dir, 'y_train.npy'),
        'y_val': os.path.join(pre_dir, 'y_val.npy'),
    }
    if all(os.path.exists(p) for p in paths.values()):
        return (np.load(paths['X_train']), np.load(paths['X_val']),
                np.load(paths['y_train']), np.load(paths['y_val']))
    return None


def ensure_preprocessed():
    pre_dir = os.path.join(os.path.dirname(__file__), 'preprocessed')
    data = load_preprocessed(pre_dir)
    if data is not None:
        return data
    try:
        import preprocessdata as pp
    except Exception as e:
        raise RuntimeError('Preprocessed data not found and preprocessdata import failed. ' + str(e))

    base_dir = os.path.dirname(__file__)
    DATA_DIR = pp.find_dataset_dir(base_dir)
    X_imgs, y_masks = pp.load_data(
        os.path.join(DATA_DIR, 'Images'),
        os.path.join(DATA_DIR, 'Segmentation1'),
        os.path.join(DATA_DIR, 'Segmentation2')
    )
    X, y = pp.preprocess_dataset(X_imgs, y_masks, target_size=(256, 256))
    from sklearn.model_selection import train_test_split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    os.makedirs(pre_dir, exist_ok=True)
    np.save(os.path.join(pre_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(pre_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(pre_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(pre_dir, 'y_val.npy'), y_val)
    return X_train, X_val, y_train, y_val


def train(args):
    if torch is None:
        raise RuntimeError('PyTorch is required. Install with: pip install torch torchvision')

    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device:', device)

    pre_dir = os.path.join(os.path.dirname(__file__), 'preprocessed')
    data = load_preprocessed(pre_dir)
    if data is None:
        print('Preprocessed arrays not found — creating them...')
        data = ensure_preprocessed()

    X_train, X_val, y_train, y_val = data
    print(f'Train samples: {len(X_train)}, Val samples: {len(X_val)}')

    train_ds = SegmentationDataset(X_train, y_train, augment=True)
    val_ds = SegmentationDataset(X_val, y_val, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = ImprovedUNet(
        in_channels=3, out_channels=3,
        features=args.features, dropout=args.dropout
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, verbose=True
    )

    best_val = float('inf')
    best_dice = 0.0
    save_path = os.path.join(os.path.dirname(__file__), 'model.pth')

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)
        train_loss = running_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * xb.size(0)
                val_dice += dice_coefficient(logits, yb) * xb.size(0)
        val_loss = val_loss / len(val_loader.dataset)
        val_dice = val_dice / len(val_loader.dataset)

        scheduler.step(val_loss)

        print(f'Epoch {epoch:03d}/{args.epochs}  '
              f'train_loss: {train_loss:.4f}  val_loss: {val_loss:.4f}  val_dice: {val_dice:.4f}')

        if val_loss < best_val or val_dice > best_dice:
            best_val = min(best_val, val_loss)
            best_dice = max(best_dice, val_dice)
            torch.save({
                'model_state_dict': model.state_dict(),
                'val_loss': best_val,
                'val_dice': best_dice,
                'epoch': epoch,
            }, save_path)
            print(f'  -> Saved best model to {save_path} (dice={best_dice:.4f})')

    print('Training complete. Best val_dice:', best_dice)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--features', type=int, default=64, help='Base feature count (32, 64, 128)')
    p.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    try:
        train(args)
    except Exception as e:
        print('Error during training:', e)
        if torch is None:
            print('PyTorch not found. Install it with: pip install torch torchvision')
