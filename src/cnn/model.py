import torch
import torch.nn as nn

class FlexibleLeNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=10, 
                 conv_filters=[6, 16], kernel_sizes=[5, 5], 
                 strides=[1, 1], paddings=[2, 0],
                 pool_type='max', use_1x1_conv=False):
        """
        Flexible LeNet-inspired architecture.
        Allows varying filters, kernels, strides, padding, and pooling type.
        """
        super(FlexibleLeNet, self).__init__()
        
        self.pool_type = pool_type
        self.use_1x1_conv = use_1x1_conv
        
        # Layer 1
        self.conv1 = nn.Conv2d(in_channels, conv_filters[0], kernel_sizes[0], strides[0], paddings[0])
        self.relu1 = nn.ReLU()
        
        if self.use_1x1_conv:
            self.conv1x1 = nn.Conv2d(conv_filters[0], conv_filters[0], kernel_size=1)
            
        if pool_type == 'max':
            self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        else:
            self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
            
        # Layer 2
        self.conv2 = nn.Conv2d(conv_filters[0], conv_filters[1], kernel_sizes[1], strides[1], paddings[1])
        self.relu2 = nn.ReLU()
        
        if pool_type == 'max':
            self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        else:
            self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
            
        # Calculate flattened size
        self.flattened_size = self._get_conv_output((1, in_channels, 28, 28))
        
        # FC layers
        self.fc1 = nn.Linear(self.flattened_size, 120)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(84, num_classes)
        
    def _get_conv_output(self, shape):
        x = torch.zeros(shape)
        x = self.conv1(x)
        x = self.relu1(x)
        if self.use_1x1_conv:
            x = self.conv1x1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        return int(torch.prod(torch.tensor(x.size()[1:])))
        
    def forward(self, x, print_shapes=False):
        if print_shapes: print(f"Input shape: {x.shape}")
        
        x = self.conv1(x)
        x = self.relu1(x)
        if print_shapes: print(f"After Conv1 shape: {x.shape}")
        
        if self.use_1x1_conv:
            x = self.conv1x1(x)
            if print_shapes: print(f"After 1x1 Conv shape: {x.shape}")
            
        x = self.pool1(x)
        if print_shapes: print(f"After Pool1 shape: {x.shape}")
        
        x = self.conv2(x)
        x = self.relu2(x)
        if print_shapes: print(f"After Conv2 shape: {x.shape}")
        
        x = self.pool2(x)
        if print_shapes: print(f"After Pool2 shape: {x.shape}")
        
        x = torch.flatten(x, 1)
        if print_shapes: print(f"After Flatten shape: {x.shape}")
        
        x = self.fc1(x)
        x = self.relu3(x)
        if print_shapes: print(f"After FC1 shape: {x.shape}")
        
        x = self.fc2(x)
        x = self.relu4(x)
        
        x = self.fc3(x)
        if print_shapes: print(f"Output shape: {x.shape}")
        return x
