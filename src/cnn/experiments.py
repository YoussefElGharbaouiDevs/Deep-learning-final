import os
import sys
import torch
import torch.nn as nn

# Add the root directory to the python path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.cnn.data import get_mnist_dataloaders
from src.cnn.model import FlexibleLeNet
from src.cnn.train import train_cnn, evaluate_cnn
from src.cnn.visualize import visualize_feature_maps
from src.utils.metrics import plot_training_curves, plot_confusion_matrix
from config import Config

class MnistMLP(nn.Module):
    def __init__(self, input_dim=784, hidden_dims=[128, 64], num_classes=10):
        super(MnistMLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dims[0])
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dims[0], hidden_dims[1])
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden_dims[1], num_classes)
        
    def forward(self, x):
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x

def run_cnn_experiments():
    config = Config()
    torch.manual_seed(config.SEED)
    
    train_loader, val_loader, test_loader, class_names = get_mnist_dataloaders(
        batch_size=config.CNN_BATCH_SIZE, 
        random_state=config.SEED
    )
    
    experiments = [
        # Baseline LeNet-like
        {
            'name': 'baseline',
            'kwargs': {'conv_filters': [6, 16], 'kernel_sizes': [5, 5], 'strides': [1, 1], 'paddings': [2, 0], 'pool_type': 'max', 'use_1x1_conv': False}
        },
        # Padding 'same' for Conv2
        {
            'name': 'padding_same',
            'kwargs': {'conv_filters': [6, 16], 'kernel_sizes': [5, 5], 'strides': [1, 1], 'paddings': [2, 2], 'pool_type': 'max', 'use_1x1_conv': False}
        },
        # Stride > 1
        {
            'name': 'stride_2',
            'kwargs': {'conv_filters': [6, 16], 'kernel_sizes': [5, 5], 'strides': [2, 1], 'paddings': [2, 0], 'pool_type': 'max', 'use_1x1_conv': False}
        },
        # Average Pooling
        {
            'name': 'avg_pool',
            'kwargs': {'conv_filters': [6, 16], 'kernel_sizes': [5, 5], 'strides': [1, 1], 'paddings': [2, 0], 'pool_type': 'avg', 'use_1x1_conv': False}
        },
        # More filters
        {
            'name': 'more_filters',
            'kwargs': {'conv_filters': [16, 32], 'kernel_sizes': [5, 5], 'strides': [1, 1], 'paddings': [2, 0], 'pool_type': 'max', 'use_1x1_conv': False}
        },
        # With 1x1 Conv
        {
            'name': 'with_1x1',
            'kwargs': {'conv_filters': [6, 16], 'kernel_sizes': [5, 5], 'strides': [1, 1], 'paddings': [2, 0], 'pool_type': 'max', 'use_1x1_conv': True}
        }
    ]
    
    for exp in experiments:
        print(f"Running CNN Experiment: {exp['name']}...")
        model = FlexibleLeNet(**exp['kwargs'])
        
        # Dimensional verification on the first batch
        if exp['name'] == 'baseline':
            print("--- Dimensional Verification ---")
            dummy_x, _ = next(iter(train_loader))
            model(dummy_x[:1], print_shapes=True)
            print("--------------------------------")
            
        train_losses, val_losses = train_cnn(model, train_loader, val_loader, config, exp['name'])
        
        plot_training_curves(
            train_losses, val_losses, 
            title=f'CNN Training Curves ({exp["name"]})', 
            save_path=os.path.join(config.RESULTS_DIR, f'cnn_curves_{exp["name"]}.png')
        )
        
        all_targets, all_preds = evaluate_cnn(model, test_loader, config, exp['name'], class_names)
        
        plot_confusion_matrix(
            all_targets, all_preds, 
            classes=class_names, 
            title=f'CNN Confusion Matrix ({exp["name"]})', 
            save_path=os.path.join(config.RESULTS_DIR, f'cnn_cm_{exp["name"]}.png')
        )
        
        # Visualization on one image
        if exp['name'] == 'baseline':
            test_img, _ = next(iter(test_loader))
            visualize_feature_maps(model, test_img[0], config, exp['name'])
            
    # MLP Comparison
    print("Running MLP on MNIST for comparison...")
    mlp_model = MnistMLP()
    exp_name = 'mlp_comparison'
    train_losses, val_losses = train_cnn(mlp_model, train_loader, val_loader, config, exp_name)
    plot_training_curves(
        train_losses, val_losses, 
        title='MLP Training Curves (MNIST)', 
        save_path=os.path.join(config.RESULTS_DIR, f'cnn_curves_{exp_name}.png')
    )
    all_targets, all_preds = evaluate_cnn(mlp_model, test_loader, config, exp_name, class_names)
    plot_confusion_matrix(
        all_targets, all_preds, 
        classes=class_names, 
        title='MLP Confusion Matrix (MNIST)', 
        save_path=os.path.join(config.RESULTS_DIR, f'cnn_cm_{exp_name}.png')
    )

if __name__ == "__main__":
    run_cnn_experiments()
