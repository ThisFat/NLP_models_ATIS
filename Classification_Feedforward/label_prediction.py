import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

class LabelPredictionModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_tags, dropout_rate=0.3):
        super(LabelPredictionModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, num_tags)

        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, word_idxs):
        word_idxs = word_idxs.long()
        embedded = self.embedding(word_idxs)

        batch_size, seq_len, embed_dim = embedded.size()
        reshaped = embedded.reshape(-1, embed_dim)

        hidden1 = F.relu(self.fc1(reshaped))

        hidden1 = self.bn1(hidden1)
        hidden1 = self.dropout(hidden1)
        
        hidden2 = F.relu(self.fc2(hidden1))
        hidden2 = self.bn2(hidden2)
        hidden2 = self.dropout(hidden2)
        
        logits = self.fc3(hidden2)

        return logits.view(batch_size, seq_len, -1)
    
def train_label_prediction_model(model, train_loader, optimizer, criterion, device='cpu', num_epochs=10, val_loader=None, scheduler=None, patience=5):
    model.train()
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0

    for epoch in range(num_epochs):
        total_loss = 0
        correct = 0
        total = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            word_idxs = batch['word_idxs']
            tag_idxs = batch['tag_idxs']
            lengths = batch['lengths']

            mask = torch.arange(word_idxs.size(1)).unsqueeze(0).to(device) < lengths.unsqueeze(1)

            optimizer.zero_grad()
            logits = model(word_idxs)

            loss = 0
            for i in range(logits.size(0)):
                loss += criterion(logits[i, :lengths[i]], tag_idxs[i, :lengths[i]])
            loss = loss / logits.size(0)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

            predictions = torch.argmax(logits, dim=2)
            correct += ((predictions == tag_idxs) & mask).sum().item()
            total += mask.sum().item()
        train_loss = total_loss/len(train_loader)
        train_acc = correct/total if total > 0 else 0.0
        print(f'Epoch {epoch+1}, Training loss.{train_loss:.4f}, Training accuracy: {train_acc:.4f}')

        if val_loader is not None:
            val_loss, val_acc = evaluate_label_prediction_model(model, val_loader, criterion, device)
            print(f'verification loss: {val_loss:.4f}, Verification of accuracy: {val_acc:.4f}')

            if scheduler is not None:
                scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Trigger early stop after round {epoch+1}")
                    model.load_state_dict(best_model_state)
                    return model
    if val_loader is not None and best_model_state is not None:
        model.load_state_dict(best_model_state)
    return model

def evaluate_label_prediction_model(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            word_idxs = batch['word_idxs']
            tag_idxs = batch['tag_idxs']
            lengths = batch['lengths']

            mask = torch.arange(word_idxs.size(1)).unsqueeze(0).to(device) < lengths.unsqueeze(1)

            logits = model(word_idxs)

            loss = 0
            for i in range(logits.size(0)):
                loss += criterion(logits[i, :lengths[i]], tag_idxs[i, :lengths[i]])
            loss = loss / logits.size(0)

            total_loss += loss.item()

            predictions = torch.argmax(logits, dim=2)
            correct += ((predictions == tag_idxs) & mask).sum().item()
            total += mask.sum().item()
        
    average_loss = total_loss / len(val_loader)
    accuracy = correct / total if total > 0 else 0.0
    print(f"Validation Loss: {average_loss:.4f}, Accuracy: {accuracy:.4f}")
    return average_loss, accuracy

def extract_labels_from_tags(tokens, predictions_tags, idx_to_tag):
    tags = [idx_to_tag[tag_id] for tag_id in predictions_tags]
    
    var_segments = {}
    current_var = None
    start_idx = None
    
    for i, tag in enumerate(tags):
        if tag != 'O': 
            if current_var != tag: 
                if current_var and start_idx is not None:
                    if current_var not in var_segments:
                        var_segments[current_var] = []
                    var_segments[current_var].append((start_idx, i-1))
                
                current_var = tag
                start_idx = i
        else: 
            if current_var and start_idx is not None:
                if current_var not in var_segments:
                    var_segments[current_var] = []
                var_segments[current_var].append((start_idx, i-1))
                current_var = None
                start_idx = None

    if current_var and start_idx is not None:
        if current_var not in var_segments:
            var_segments[current_var] = []
        var_segments[current_var].append((start_idx, len(tags)-1))
    
    var_values = {}
    for var, segments in var_segments.items():
        values = []
        for start, end in segments:
            values.append(' '.join(tokens[start:end+1]))
        var_values[var] = ' '.join(values)
    
    return var_values