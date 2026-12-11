from torch import nn
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)  
        self.flatten = nn.Flatten()
        self.saida = nn.Linear(8 * 16 * 16, 10) 

    def forward(self, x):
            x = self.conv(x)       
            x = self.relu(x)       
            x = self.pool(x)       
            x = self.flatten(x)    
            return self.saida(x)   
    