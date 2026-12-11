import torch.optim as optim
from model import CNN
from torch import nn
from dataset import get_dataloaders
import torch
if __name__ == "__main__":
    treino, teste = get_dataloaders()
    net = CNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)
    for epoca in range(5):
        for imagens, respostas in treino:
            saidas = net(imagens)
            loss = criterion(saidas, respostas)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(epoca, loss.item())
    torch.save(net.state_dict(), "modelo.pth")
    