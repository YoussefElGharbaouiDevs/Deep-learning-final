import os
import sys
import torch

# Add the root directory to the python path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.mlp.data import get_breast_cancer_dataloaders
from src.mlp.model import CustomMLP, get_sequential_mlp
from src.mlp.train import train_mlp, evaluate_mlp
from src.utils.metrics import plot_training_curves, plot_confusion_matrix
from config import Config

def inspect_mlp_parameters(model, when="Before Training"):
    print(f"\n=== MLP Parameter Inspection ({when}) ===")
    
    # state_dict inspection
    state_dict = model.state_dict()
    print(f"1. Keys in state_dict: {list(state_dict.keys())}")
    for k, v in state_dict.items():
        print(f"  - Key: {k:<15} | Shape: {str(list(v.shape)):<15} | Mean: {v.mean().item():.6f} | Std: {v.std().item():.6f}")
    
    # named_parameters inspection
    print("\n2. Inspecting named_parameters():")
    for name, param in model.named_parameters():
        print(f"  - Name: {name:<15} | Requires Grad: {param.requires_grad:<5} | Shape: {str(list(param.shape)):<15} | L2 Norm: {param.norm().item():.6f}")
    print("=" * (40 + len(when)) + "\n")

def run_mlp_experiments():
    config = Config()
    
    # Set seed for reproducibility
    torch.manual_seed(config.SEED)
    
    # Get DataLoaders
    train_loader, val_loader, test_loader, input_dim, class_names = get_breast_cancer_dataloaders(
        batch_size=config.MLP_BATCH_SIZE, 
        random_state=config.SEED
    )
    
    # Experiments: Initialization Strategies
    init_strategies = ['normal', 'constant', 'xavier']
    
    for strategy in init_strategies:
        print(f"Running MLP Experiment with '{strategy}' initialization...")
        
        # Initialize model
        model = CustomMLP(input_dim=input_dim, hidden_dims=config.MLP_HIDDEN_DIMS, init_strategy=strategy)
        
        # Inspection before training
        if strategy == 'normal':
            inspect_mlp_parameters(model, when=f"Before Training - {strategy} init")
            
        # Train
        experiment_name = f'custom_{strategy}'
        train_losses, val_losses = train_mlp(model, train_loader, val_loader, config, experiment_name)
        
        # Inspection after training
        if strategy == 'normal':
            inspect_mlp_parameters(model, when=f"After Training - {strategy} init")
            
        # Plot curves
        plot_training_curves(
            train_losses, val_losses, 
            title=f'MLP Training Curves ({strategy} init)', 
            save_path=os.path.join(config.RESULTS_DIR, f'mlp_curves_{strategy}.png')
        )
        
        # Evaluate on Test Set
        all_targets, all_preds = evaluate_mlp(model, test_loader, config, experiment_name, class_names)
        
        # Plot Confusion Matrix
        plot_confusion_matrix(
            all_targets, all_preds, 
            classes=class_names, 
            title=f'Confusion Matrix ({strategy} init)', 
            save_path=os.path.join(config.RESULTS_DIR, f'mlp_cm_{strategy}.png')
        )
        print("-" * 50)
        
    print("Running nn.Sequential MLP Baseline...")
    seq_model = get_sequential_mlp(input_dim=input_dim, hidden_dims=config.MLP_HIDDEN_DIMS)
    experiment_name = 'sequential_baseline'
    train_losses, val_losses = train_mlp(seq_model, train_loader, val_loader, config, experiment_name)
    plot_training_curves(
        train_losses, val_losses, 
        title='MLP Training Curves (Sequential Baseline)', 
        save_path=os.path.join(config.RESULTS_DIR, 'mlp_curves_sequential.png')
    )
    all_targets, all_preds = evaluate_mlp(seq_model, test_loader, config, experiment_name, class_names)
    plot_confusion_matrix(
        all_targets, all_preds, 
        classes=class_names, 
        title='Confusion Matrix (Sequential Baseline)', 
        save_path=os.path.join(config.RESULTS_DIR, 'mlp_cm_sequential.png')
    )

if __name__ == "__main__":
    run_mlp_experiments()
