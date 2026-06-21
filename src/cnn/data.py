import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

def get_mnist_dataloaders(batch_size=64, val_split=0.15, random_state=42):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Download and load the training data
    full_train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    
    # Create Train / Val split
    val_size = int(len(full_train_dataset) * val_split)
    train_size = len(full_train_dataset) - val_size
    
    generator = torch.Generator().manual_seed(random_state)
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size], generator=generator)
    
    # Load test data
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, [str(i) for i in range(10)]
