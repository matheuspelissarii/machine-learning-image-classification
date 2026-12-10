import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_dataloaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    batch_size = 100
    treino = datasets.CIFAR10(root="data", train=True, download=True, transform = transform)
    teste = datasets.CIFAR10(root="data", train=False, download=True, transform = transform)

    DataTreino = DataLoader(treino, batch_size=batch_size, shuffle=True) 
    DataTeste = DataLoader(teste, batch_size=batch_size, shuffle=False)
    return DataTreino, DataTeste