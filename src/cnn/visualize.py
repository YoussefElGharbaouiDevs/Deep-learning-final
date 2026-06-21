import torch
import matplotlib.pyplot as plt
import os
import numpy as np

def visualize_feature_maps(model, image, config, experiment_name):
    model.eval()
    
    # Hooks to store feature maps
    activation = {}
    def get_activation(name):
        def hook(model, input, output):
            activation[name] = output.detach()
        return hook

    # Register hooks
    hooks = []
    hooks.append(model.conv1.register_forward_hook(get_activation('conv1')))
    hooks.append(model.conv2.register_forward_hook(get_activation('conv2')))
    
    device = config.DEVICE
    image = image.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(image)
        
    for layer, act in activation.items():
        act = act.cpu().numpy()[0] # Shape: (channels, H, W)
        num_channels = act.shape[0]
        
        # Plot first 6 channels
        num_plots = min(6, num_channels)
        fig, axes = plt.subplots(1, num_plots, figsize=(15, 3))
        if num_plots == 1:
            axes = [axes]
            
        for i in range(num_plots):
            axes[i].imshow(act[i], cmap='viridis')
            axes[i].axis('off')
            axes[i].set_title(f'Filter {i}')
            
        plt.suptitle(f'Feature Maps - Layer {layer}')
        plt.tight_layout()
        plt.savefig(os.path.join(config.RESULTS_DIR, f'cnn_{experiment_name}_fmaps_{layer}.png'))
        plt.close()
        
    for h in hooks:
        h.remove()
