import torch
import torch.nn as nn

class CustomMLP(nn.Module):
    """
    Custom MLP implementation extending nn.Module.
    Includes weight initialization options.
    """
    def __init__(self, input_dim, hidden_dims=[64, 32], init_strategy='normal'):
        super(CustomMLP, self).__init__()
        
        self.fc1 = nn.Linear(input_dim, hidden_dims[0])
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dims[1], 1)
        # Using BCEWithLogitsLoss, so no Sigmoid at the end
        
        self._initialize_weights(init_strategy)
        
    def forward(self, x):
        out = self.fc1(x)
        out = self.relu1(out)
        out = self.fc2(out)
        out = self.relu2(out)
        out = self.fc3(out)
        return out
        
    def _initialize_weights(self, strategy):
        """
        Initializes weights of the linear layers based on the selected strategy.
        """
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if strategy == 'normal':
                    nn.init.normal_(m.weight, mean=0, std=0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif strategy == 'constant':
                    nn.init.constant_(m.weight, 0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
                elif strategy == 'xavier':
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)

def get_sequential_mlp(input_dim, hidden_dims=[64, 32]):
    """
    Returns an equivalent MLP using nn.Sequential.
    """
    model = nn.Sequential(
        nn.Linear(input_dim, hidden_dims[0]),
        nn.ReLU(),
        nn.Linear(hidden_dims[0], hidden_dims[1]),
        nn.ReLU(),
        nn.Linear(hidden_dims[1], 1)
    )
    return model
