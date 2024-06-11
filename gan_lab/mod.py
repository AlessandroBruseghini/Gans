import torch
from torch import nn
import io
import matplotlib.pyplot as plt

def get_noise(n_vect:int, z_dim:int, device):
    '''
    Genera un vettore di numeri random
    Input:
        n_vect: n° di vettori da generare
        z_dim: dimensione di ciascun vettore
        device
    
    Output:
        torch.Tensor
    '''

    return torch.randn(size=(n_vect, z_dim), device=device)



class Generator(nn.Module):

    def __init__(self, z_dim=10, im_chan=1, hidden_dim=64):
        super(Generator, self).__init__()
        self.z_dim = z_dim
        # Build the neural network
        self.gen = nn.Sequential(
            self.make_gen_block(z_dim, hidden_dim * 4),
            self.make_gen_block(hidden_dim * 4, hidden_dim * 2, kernel_size=4, stride=1),
            self.make_gen_block(hidden_dim * 2, hidden_dim),
            self.make_gen_block(hidden_dim, im_chan, kernel_size=4, final_layer=True),
        )



    def make_gen_block(self, input_channels, output_channels, kernel_size=3, stride=2, final_layer=False):

        if not final_layer:
            return nn.Sequential(
                nn.ConvTranspose2d(input_channels, output_channels, kernel_size, stride),
                nn.BatchNorm2d(output_channels),
                nn.ReLU(inplace=True),
            )
        else:
            return nn.Sequential(
                nn.ConvTranspose2d(input_channels, output_channels, kernel_size, stride),
                nn.Tanh(),
            )
        


    def forward(self, noise):
        x = noise.view(len(noise), self.z_dim, 1, 1)
        return self.gen(x)



def create_img(PATH):
    plt.rcParams['figure.figsize'] = [7.50, 3.50]
    plt.rcParams['figure.autolayout'] = True
    
    M2 = Generator(64).to('cpu')
    M2.load_state_dict(torch.load(f=PATH))

    z = get_noise(1,64,'cpu')

    M2.eval()

    with torch.inference_mode():
        img = M2(z)
    
    plt.imshow(img[0].permute(1,2,0), cmap='gray')

    img_buf = io.BytesIO()
    
    plt.savefig(img_buf, format='png')
    plt.close()
    
    return img_buf