
import torch
from torch import nn

'''Instazioare un modello TinyVGG'''

class ClassifierV0(nn.Module):
    def __init__(self, in_shape:int, out_shape:int, hidden_units:int):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=in_shape,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2)
        )
        self.block3 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=16*16*hidden_units, out_features=out_shape)
        )
    
    def forward(self, x:torch.tensor):
        return self.block3(self.block2(self.block1(x))) 
    
    
