import torch
import torch.nn as nn
import torch.optim as optim
import os
import logging
from src.utils.logger import setup_logger
from src.utils.metrics import calculate_classification_metrics

def train_mlp(model, train_loader, val_loader, config, experiment_name):
    """
    Trains the MLP model.
    Saves the best model based on validation F1 score.
    """
    log_file = os.path.join(config.RESULTS_DIR, f'mlp_{experiment_name}.log')
    logger = setup_logger(f'mlp_{experiment_name}', log_file)
    
    device = config.DEVICE
    model.to(device)
    
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.MLP_LEARNING_RATE)
    
    train_losses = []
    val_losses = []
    best_val_f1 = 0.0
    
    logger.info(f"Starting training for {experiment_name} on {device}")
    
    for epoch in range(config.MLP_EPOCHS):
        # Training Phase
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
        
        # Validation Phase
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
                
                # Convert logits to probabilities and then binary predictions
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())
                
        epoch_val_loss /= len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        
        # Calculate metrics
        metrics = calculate_classification_metrics(all_targets, all_preds)
        val_f1 = metrics['f1']
        
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(f"Epoch {epoch+1:03d}/{config.MLP_EPOCHS} - Train Loss: {epoch_train_loss:.4f} - Val Loss: {epoch_val_loss:.4f} - Val F1: {val_f1:.4f}")
            
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model_save_path = os.path.join(config.MODELS_DIR, f'mlp_{experiment_name}_best.pth')
            torch.save(model.state_dict(), model_save_path)
            
    logger.info(f"Training completed. Best Validation F1: {best_val_f1:.4f}")
    return train_losses, val_losses

def evaluate_mlp(model, test_loader, config, experiment_name, class_names):
    """
    Evaluates the model on the test set.
    """
    logger = logging.getLogger(f'mlp_{experiment_name}')
    device = config.DEVICE
    
    # Load best model
    model_save_path = os.path.join(config.MODELS_DIR, f'mlp_{experiment_name}_best.pth')
    model.load_state_dict(torch.load(model_save_path))
    model.to(device)
    model.eval()
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_batch.cpu().numpy())
            
    metrics = calculate_classification_metrics(all_targets, all_preds)
    logger.info("--- Test Set Evaluation ---")
    logger.info(f"Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"Precision: {metrics['precision']:.4f}")
    logger.info(f"Recall:    {metrics['recall']:.4f}")
    logger.info(f"F1 Score:  {metrics['f1']:.4f}")
    
    return all_targets, all_preds
