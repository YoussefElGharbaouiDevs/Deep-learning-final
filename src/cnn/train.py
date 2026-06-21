import torch
import torch.nn as nn
import torch.optim as optim
import os
import logging
from src.utils.logger import setup_logger
from src.utils.metrics import calculate_classification_metrics

def train_cnn(model, train_loader, val_loader, config, experiment_name):
    log_file = os.path.join(config.RESULTS_DIR, f'cnn_{experiment_name}.log')
    logger = setup_logger(f'cnn_{experiment_name}', log_file)
    
    device = config.DEVICE
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.CNN_LEARNING_RATE)
    
    train_losses = []
    val_losses = []
    best_val_acc = 0.0
    
    logger.info(f"Starting training for {experiment_name} on {device}")
    
    for epoch in range(config.CNN_EPOCHS):
        model.train()
        epoch_train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            epoch_train_loss += loss.item() * X_batch.size(0)
            
        epoch_train_loss /= len(train_loader.dataset)
        train_losses.append(epoch_train_loss)
        
        model.eval()
        epoch_val_loss = 0.0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                epoch_val_loss += loss.item() * X_batch.size(0)
                
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())
                
        epoch_val_loss /= len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        
        metrics = calculate_classification_metrics(all_targets, all_preds)
        val_acc = metrics['accuracy']
        
        logger.info(f"Epoch {epoch+1:02d}/{config.CNN_EPOCHS} - Train Loss: {epoch_train_loss:.4f} - Val Loss: {epoch_val_loss:.4f} - Val Acc: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_save_path = os.path.join(config.MODELS_DIR, f'cnn_{experiment_name}_best.pth')
            torch.save(model.state_dict(), model_save_path)
            
    logger.info(f"Training completed. Best Validation Accuracy: {best_val_acc:.4f}")
    return train_losses, val_losses

def evaluate_cnn(model, test_loader, config, experiment_name, class_names):
    logger = logging.getLogger(f'cnn_{experiment_name}')
    device = config.DEVICE
    
    model_save_path = os.path.join(config.MODELS_DIR, f'cnn_{experiment_name}_best.pth')
    model.load_state_dict(torch.load(model_save_path))
    model.to(device)
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())
            
    metrics = calculate_classification_metrics(all_targets, all_preds)
    logger.info("--- Test Set Evaluation ---")
    logger.info(f"Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall:    {metrics['recall']:.4f}")
    logger.info(f"F1 Score:  {metrics['f1']:.4f}")
    
    return all_targets, all_preds
