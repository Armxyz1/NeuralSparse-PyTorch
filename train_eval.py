import math
import os
import random
import numpy as np
import torch
from ogb.nodeproppred import PygNodePropPredDataset, Evaluator
from tqdm import tqdm
from torch_geometric.loader import RandomNodeLoader
from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
from torch_geometric.data.storage import GlobalStorage
from torch_geometric.utils import scatter
from model_sparse import GumbelGCN
from model_normal import NormalGCN
torch.manual_seed(0)

def train_eval(
    data_dir='./data', 
    mode='sparse',
    train_parts=100, 
    val_parts=25, 
    test_parts=25, 
    epochs=100, 
    lr=1e-3, 
    weight_decay=5e-4, 
    temperature=0.05, 
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'), 
    hidden1=16, 
    hidden2=16,
    k=5,
    input_dim=8,
    output_dim=112,
    edge_feature_dim=8,
    anneal_rate=1e-3,
    anneal_every=100,
    num_samples=1,
    seed=0,
    ):

    # Seed everything (model init, Gumbel noise, random node partitions)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # Load the dataset
    # ogb calls torch.load on its processed file; since torch 2.6 that only allows
    # allowlisted classes (weights_only=True), so allowlist PyG's data classes
    # instead of disabling the check.
    with torch.serialization.safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage]):
        dataset = PygNodePropPredDataset('ogbn-proteins', root=data_dir)
    splitted_idx = dataset.get_idx_split()
    data = dataset[0]
    data.node_species = None
    data.y = data.y.to(torch.float)

    # Initialize features of nodes by aggregating edge features
    row, col = data.edge_index
    data.x = scatter(data.edge_attr, col, dim_size=data.num_nodes, reduce='sum')

    # Create masks for training, validation, and test nodes
    mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    mask[splitted_idx["train"]] = True
    data['train_mask'] = mask

    mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    mask[splitted_idx["valid"]] = True
    data['valid_mask'] = mask

    mask = torch.zeros(data.num_nodes, dtype=torch.bool)
    mask[splitted_idx["test"]] = True
    data['test_mask'] = mask

    # Create data loaders
    train_loader = RandomNodeLoader(data, num_parts=train_parts, shuffle=True)
    val_loader = RandomNodeLoader(data, num_parts=val_parts, shuffle=False)
    test_loader = RandomNodeLoader(data, num_parts=test_parts, shuffle=False)

    # Initialize the model
    if mode == 'sparse':
        model = GumbelGCN(input_dim, output_dim, edge_feature_dim, k, device, hidden1, hidden2, temperature).to(device)
    else:
        model = NormalGCN(input_dim, output_dim, edge_feature_dim, k, device, hidden1, hidden2, temperature).to(device)

    # Set up the optimizer with weight decay for the first convolutional layer
    optimizer = torch.optim.Adam([
    {'params': model.conv.conv1.parameters(), 'weight_decay': weight_decay},
    {'params': [p for n, p in model.named_parameters() if 'conv.conv1' not in n], 'weight_decay': 0}
    ], lr)

    # Save path
    if mode == 'sparse':
        save_path = './sparse_wts/'
    else:
        save_path = './normal_wts/'
    os.makedirs(save_path, exist_ok=True)

    # Standard OGB metric: ROC-AUC per task over the whole split, averaged over the 112 tasks
    evaluator = Evaluator('ogbn-proteins')

    # Define the loss function
    criterion = torch.nn.BCEWithLogitsLoss()

    patience = 10
    best_val = float('-inf')
    patience_counter = 0
    step = 0

    # Training loop
    for epoch in range(1, epochs + 1):
        model.train()
        pbar = tqdm(total=len(train_loader))
        pbar.set_description(f'Training epoch: {epoch:03d}')

        train_total_loss = train_total_examples = 0

        # Iterate over the training data
        for data in train_loader:
            edge_index = data.edge_index
            edge_attr = data.edge_attr
            x = data.x.to(device)
            edge_index = edge_index.to(device)
            edge_attr = edge_attr.to(device)
            num_nodes = data.num_nodes
            train_mask = data.train_mask
            y = data.y[train_mask].to(device)

            # Zero the gradients
            optimizer.zero_grad()
            
            # Temperature annealing (paper, Sec. 5): tau = max(tau_min, exp(-r * step)),
            # updated every `anneal_every` steps. anneal_rate <= 0 keeps tau fixed.
            if mode == 'sparse' and anneal_rate > 0 and step % anneal_every == 0:
                model.temperature = max(temperature, math.exp(-anneal_rate * step))
            step += 1

            # Forward pass + loss. NeuralSparse (Algorithm 1) draws l sparsified
            # subgraphs per step and averages the loss over them.
            n_samples = num_samples if mode == 'sparse' else 1
            loss = 0
            for _ in range(n_samples):
                logits = model(num_nodes, edge_index, edge_attr, x, train_mask, training=True)
                loss = loss + criterion(logits, y) / n_samples
            
            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            train_total_loss += loss.item() * train_mask.sum().item()
            train_total_examples += train_mask.sum().item()

            # Update the progress bar
            pbar.update(1)

        pbar.close()
        torch.cuda.empty_cache()

        # Validation loop
        model.eval()
        pbar = tqdm(total=len(val_loader))
        pbar.set_description(f'Validation epoch: {epoch:03d}')

        val_true, val_pred = [], []

        # Iterate over the validation data
        for data in val_loader:
            valid_mask = data.valid_mask
            if valid_mask.sum() == 0:
                pbar.update(1)
                continue

            edge_index = data.edge_index
            edge_attr = data.edge_attr
            x = data.x.to(device)
            edge_index = edge_index.to(device)
            edge_attr = edge_attr.to(device)
            num_nodes = data.num_nodes
            y = data.y[valid_mask].to(device)

            # Forward pass
            logits = model(num_nodes, edge_index, edge_attr, x, valid_mask, training=False)

            probs = torch.sigmoid(logits)

            val_true.append(y.cpu())
            val_pred.append(probs.detach().cpu())

            # Update the progress bar
            pbar.update(1)

        pbar.close()

        val_auc = evaluator.eval({'y_true': torch.cat(val_true), 'y_pred': torch.cat(val_pred)})['rocauc']

        torch.save(model.state_dict(), save_path + 'curr_model.pth')

        tau = f', tau: {model.temperature:.4f}' if mode == 'sparse' else ''
        print(f'Epoch: {epoch:03d}, Train Loss: {train_total_loss / train_total_examples:.4f}, Val ROC AUC: {val_auc:.4f}{tau}')

        # Early stopping
        if val_auc > best_val:
            best_val = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), save_path + 'best_model.pth')

        else:
            patience_counter += 1
            if patience_counter == patience:
                print(f'Early stopping at epoch: {epoch}')
                break

        torch.cuda.empty_cache()
        print()

    del model

    # Test the model
    if mode == 'sparse':
        model = GumbelGCN(input_dim, output_dim, edge_feature_dim, k, device, hidden1, hidden2, temperature).to(device)
    else:
        model = NormalGCN(input_dim, output_dim, edge_feature_dim, k, device, hidden1, hidden2, temperature).to(device)

    model.load_state_dict(torch.load(save_path + 'best_model.pth'))
    model.to(device)
    model.eval()
    pbar = tqdm(total=len(test_loader))
    pbar.set_description(f'Testing')

    test_true, test_pred = [], []

    # Iterate over the test data
    for data in test_loader:
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        x = data.x.to(device)
        edge_index = edge_index.to(device)
        edge_attr = edge_attr.to(device)
        num_nodes = data.num_nodes
        test_mask = data.test_mask
        y = data.y[test_mask].to(device)

        if test_mask.sum() == 0:
            pbar.update(1)
            continue

        # Forward pass
        logits = model(num_nodes, edge_index, edge_attr, x, test_mask, training=False)

        probs = torch.sigmoid(logits)

        test_true.append(y.cpu())
        test_pred.append(probs.detach().cpu())

        # Update the progress bar
        pbar.update(1)

    pbar.close()

    test_auc = evaluator.eval({'y_true': torch.cat(test_true), 'y_pred': torch.cat(test_pred)})['rocauc']
    print(f'Best Val ROC AUC: {best_val:.4f}, Test ROC AUC: {test_auc:.4f}')
    return best_val, test_auc
    torch.cuda.empty_cache()

