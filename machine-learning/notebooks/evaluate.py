import torch
from model import CNN
from dataset import get_dataloaders

if __name__ == "__main__":
    treino, teste = get_dataloaders()
    net = CNN()
    net.load_state_dict(torch.load("modelo.pth"))
    net.eval()

    acertos = 0
    total = 0
    with torch.no_grad():
        for imagens, respostas in teste:
            saidas = net(imagens)
            previsoes = saidas.argmax(dim=1)
            acertos += (previsoes == respostas).sum().item()
            total += respostas.size(0)
    print("Acuracia:", acertos / total)