import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
import torchvision.transforms as transforms 
from tqdm import tqdm
from model.resnet import ResNet110

os.makedirs("checkpoints", exist_ok=True)
data_root = "/home/jaeyi/code/vggnet-reimplementation/data/datasets/cifar-10"

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), 
                         (0.2023, 0.1994, 0.2010)),
])

val_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), 
                         (0.2023, 0.1994, 0.2010)),
])

batch_size = 128 
train_ds = CIFAR10(root=data_root, train=True, download=False, transform=train_transform)
val_ds = CIFAR10(root=data_root, train=False, download=False, transform=val_transform)

train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ResNet110(10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr = 0.01, momentum=0.9, weight_decay=1e-4)

def adjust_lr(optimizer, epoch):
    if epoch < 2:
        lr = 0.01
    elif epoch < 60:
        lr = 0.1
    elif epoch < 120:
        lr = 0.01
    else:
        lr = 0.001
    return lr

epochs = 200
best_val_acc = 0.0

for epoch in range(1, epochs+1):
    lr = adjust_lr(optimizer, epoch)
    print(f"Epoch {epoch}/{epochs} - lr : {lr:.5f}")
    model.train()
    total_loss = 0
    for imgs, lbls in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
        imgs, lbls = imgs.to(device), lbls.to(device)
        
        optimizer.zero_grad() 
        outputs = model(imgs)
        loss = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_train_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch}/{epochs} -> Train loss : {avg_train_loss:.4f}")


    #Validation 
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():    
        for imgs, lbls in tqdm(val_loader, desc="Validation", leave=False):
            imgs, lbls = imgs.to(device), lbls.to(device)
            outputs = model(imgs)
            _, preds = outputs.max(1)
            correct += (preds == lbls).sum().item()
            total += lbls.size(0)
        
        val_acc = correct / total
        print(f"Validation Acc : {100 * val_acc:.2f} %")
            
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "checkpoints/best_resnet.pth")
            print(f"Saved new Best model (Val acc : {100 * best_val_acc:.2f} %")

