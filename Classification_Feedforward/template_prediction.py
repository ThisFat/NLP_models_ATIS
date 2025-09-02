import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

class TemplatePredictionModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_templates, dropout_rate=0.3):
        super(TemplatePredictionModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, num_templates)

        self.dropout = nn.Dropout(dropout_rate)
        
        self.attention = nn.Linear(embed_dim, 1)

    def forward(self, word_idxs, lengths):
        word_idxs = word_idxs.long()
        lengths = lengths.long()
        embedded = self.embedding(word_idxs)
        
        attention_scores = self.attention(embedded).squeeze(-1)
        mask = torch.arange(embedded.size(1)).unsqueeze(0).to(word_idxs.device) < lengths.unsqueeze(1)
        attention_scores = attention_scores.masked_fill(~mask, -1e9)
        attention_weights = F.softmax(attention_scores, dim=1)

        context = torch.bmm(attention_weights.unsqueeze(1), embedded).squeeze(1)
        
        hidden1 = F.relu(self.fc1(context))
        hidden1 = self.bn1(hidden1)
        hidden1 = self.dropout(hidden1)
        
        hidden2 = F.relu(self.fc2(hidden1))
        hidden2 = self.bn2(hidden2)
        hidden2 = self.dropout(hidden2)
        
        logits = self.fc3(hidden2)
        return logits

def train_template_prediction_model(model, train_loader, optimizer, criterion, device, num_epochs = 10, val_loader=None, scheduler=None, patience=5):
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
            lengths = batch['lengths']
            template_ids = batch['template_ids']

            optimizer.zero_grad()
            logits = model(word_idxs, lengths)
            loss = criterion(logits, template_ids)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == template_ids).sum().item()
            total += template_ids.size(0)
        train_loss = total_loss/len(train_loader)
        train_acc = correct/total if total > 0 else 0.0
        print(f'Epoch {epoch+1}, training loss: {train_loss:.4f}, Training accuracy: {train_acc:.4f}')
        if val_loader is not None:
            val_loss, val_acc = evaluate_template_prediction_model(model, val_loader, criterion, device)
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


def evaluate_template_prediction_model(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Evaluating"):
            word_idxs = batch['word_idxs']
            lengths = batch['lengths']
            template_ids = batch['template_ids']

            logits = model(word_idxs, lengths)
            loss = criterion(logits, template_ids)

            total_loss += loss.item()
            predictions = torch.argmax(logits, dim=1)
            correct += (predictions == template_ids).sum().item()
            total += template_ids.size(0)
    
    average_loss = total_loss / len(val_loader)
    accuracy = correct / total if total > 0 else 0.0
    print(f"Validation Loss: {average_loss:.4f}, Accuracy: {accuracy:.4f}")
    return average_loss, accuracy