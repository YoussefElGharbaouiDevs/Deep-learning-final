import torch
import torch.nn.functional as F

def conv2d_manual(x, kernel, stride=1, padding=0):
    """
    Manual implementation of 2D Cross-Correlation (Convolution without weight flipping).
    x: (batch_size, in_channels, height, width)
    kernel: (out_channels, in_channels, kernel_height, kernel_width)
    """
    B, C, H, W = x.shape
    out_C, in_C, kH, kW = kernel.shape
    assert C == in_C, "Input channels must match kernel input channels"
    
    if padding > 0:
        x_pad = torch.zeros((B, C, H + 2*padding, W + 2*padding), dtype=x.dtype, device=x.device)
        x_pad[:, :, padding:padding+H, padding:padding+W] = x
        x = x_pad
        H, W = x.shape[2], x.shape[3]
        
    out_H = (H - kH) // stride + 1
    out_W = (W - kW) // stride + 1
    
    out = torch.zeros((B, out_C, out_H, out_W), dtype=x.dtype, device=x.device)
    
    for b in range(B):
        for oc in range(out_C):
            for i in range(out_H):
                for j in range(out_W):
                    h_start = i * stride
                    h_end = h_start + kH
                    w_start = j * stride
                    w_end = w_start + kW
                    
                    region = x[b, :, h_start:h_end, w_start:w_end]
                    out[b, oc, i, j] = torch.sum(region * kernel[oc])
                    
    return out

def max_pool2d_manual(x, kernel_size, stride=None):
    if stride is None:
        stride = kernel_size
        
    B, C, H, W = x.shape
    out_H = (H - kernel_size) // stride + 1
    out_W = (W - kernel_size) // stride + 1
    
    out = torch.zeros((B, C, out_H, out_W), dtype=x.dtype, device=x.device)
    
    for b in range(B):
        for c in range(C):
            for i in range(out_H):
                for j in range(out_W):
                    h_start = i * stride
                    h_end = h_start + kernel_size
                    w_start = j * stride
                    w_end = w_start + kernel_size
                    
                    region = x[b, c, h_start:h_end, w_start:w_end]
                    out[b, c, i, j] = torch.max(region)
                    
    return out

def avg_pool2d_manual(x, kernel_size, stride=None):
    if stride is None:
        stride = kernel_size
        
    B, C, H, W = x.shape
    out_H = (H - kernel_size) // stride + 1
    out_W = (W - kernel_size) // stride + 1
    
    out = torch.zeros((B, C, out_H, out_W), dtype=x.dtype, device=x.device)
    
    for b in range(B):
        for c in range(C):
            for i in range(out_H):
                for j in range(out_W):
                    h_start = i * stride
                    h_end = h_start + kernel_size
                    w_start = j * stride
                    w_end = w_start + kernel_size
                    
                    region = x[b, c, h_start:h_end, w_start:w_end]
                    out[b, c, i, j] = torch.mean(region)
                    
    return out

def verify_operations():
    print("--- Verifying Manual Operations vs PyTorch ---")
    torch.manual_seed(42)
    
    # 1. Conv2D Verification
    x = torch.randn(2, 3, 5, 5) # B, C, H, W
    kernel = torch.randn(4, 3, 3, 3) # out_C, in_C, kH, kW
    
    out_manual = conv2d_manual(x, kernel, stride=1, padding=1)
    out_pt = F.conv2d(x, kernel, stride=1, padding=1)
    
    conv_diff = torch.max(torch.abs(out_manual - out_pt)).item()
    print(f"Conv2D Max Difference: {conv_diff:.6e} -> {'OK' if conv_diff < 1e-5 else 'FAIL'}")
    
    # 2. MaxPool2D Verification
    out_manual = max_pool2d_manual(x, kernel_size=2, stride=2)
    out_pt = F.max_pool2d(x, kernel_size=2, stride=2)
    
    max_diff = torch.max(torch.abs(out_manual - out_pt)).item()
    print(f"MaxPool2D Max Difference: {max_diff:.6e} -> {'OK' if max_diff < 1e-5 else 'FAIL'}")
    
    # 3. AvgPool2D Verification
    out_manual = avg_pool2d_manual(x, kernel_size=2, stride=2)
    out_pt = F.avg_pool2d(x, kernel_size=2, stride=2)
    
    avg_diff = torch.max(torch.abs(out_manual - out_pt)).item()
    print(f"AvgPool2D Max Difference: {avg_diff:.6e} -> {'OK' if avg_diff < 1e-5 else 'FAIL'}")

if __name__ == "__main__":
    verify_operations()
