import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import random
from collections import Counter


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


with open('data/word2idx.json', encoding="utf-8") as f:
    word2idx = json.load(f)
with open('data/tag_dict.json', encoding="utf-8") as f:
    tag2id = json.load(f)
id2tag = {v: k for k, v in tag2id.items()}

pad_token_id = word2idx["<pad>"]
num_tags = len(tag2id)

embeddings = np.load("data/embeddings.npy")
embed_dim = embeddings.shape[1]
vocab_size = embeddings.shape[0]


class TaggingDataset(Dataset):
    def __init__(self, path, split="train", split_type="question",  word2idx=None, tag2id=None):

        self.word2idx = word2idx or {}
        self.tag2id = tag2id or {}

        with open(path, 'r') as f:
            all_data = json.load(f)
        split_key = f"{split_type}_split"
        self.data = [item for item in all_data if item.get(split_key) == split]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        input_ids = torch.tensor(item["input_ids"], dtype=torch.long)
        tag_ids = torch.tensor(item["tag_ids"], dtype=torch.long)
        return input_ids, tag_ids


class LinearTaggingClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_tags, embeddings=None):
        super().__init__()
        if embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(torch.tensor(embeddings, dtype=torch.float), freeze=False)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.classifier = nn.Linear(embedding_dim, num_tags)

    def forward(self, input_ids):
        x = self.embedding(input_ids) 
        logits = self.classifier(x)    
        return logits


def compute_accuracy(preds, labels, mask):
    preds = preds[mask]
    labels = labels[mask]
    correct = (preds == labels).sum().item()
    total = len(labels)
    return correct / total if total > 0 else 0

def train(model, train_loader, val_loader, optimizer, loss_fn, device, num_epochs=100, patience=15):
    best_acc = 0.0
    patience_counter = 0
    best_path = "best_tagging_model.pt"
    train_losses, val_accuracies = [], []

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0

        for input_ids, tag_ids in train_loader:
            input_ids, tag_ids = input_ids.to(device), tag_ids.to(device)
            optimizer.zero_grad()
            logits = model(input_ids)
            loss = loss_fn(logits.view(-1, logits.shape[-1]), tag_ids.view(-1))
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        train_losses.append(epoch_loss)
        print(f"[Train] Epoch {epoch+1}, Loss: {epoch_loss:.4f}")

        acc = evaluate(model, val_loader, device)
        val_accuracies.append(acc)

        if acc > best_acc:
            best_acc = acc
            patience_counter = 0
            torch.save(model.state_dict(), best_path)
            print("[Info] New best model saved.")
        else:
            patience_counter += 1
            print(f"[Info] No improvement. Patience {patience_counter}/{patience}")
            if patience_counter >= patience:
                print("[Early Stopping] Stopping training.")
                break


    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path))
    return model


def evaluate(model, dataloader, device):
    model.eval()
    all_preds, all_labels, all_masks = [], [], []

    with torch.no_grad():
        for input_ids, tag_ids in dataloader:
            input_ids, tag_ids = input_ids.to(device), tag_ids.to(device)
            logits = model(input_ids)
            preds = torch.argmax(logits, dim=-1)
            mask = input_ids != pad_token_id

            all_preds.append(preds.cpu())
            all_labels.append(tag_ids.cpu())
            all_masks.append(mask.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)
    all_masks = torch.cat(all_masks)

    acc = compute_accuracy(all_preds, all_labels, all_masks)
    print(f"[Eval] Accuracy: {acc:.4f}")
    return acc


if __name__ == "__main__":
    path = "data/tagging_data.json"
    train_dataset = TaggingDataset(path, split="train", split_type="question")
    val_dataset = TaggingDataset(path, split="dev", split_type="question")
    test_dataset = TaggingDataset(path, split="test", split_type="question")

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    test_loader = DataLoader(test_dataset, batch_size=32)

    model = LinearTaggingClassifier(vocab_size, embed_dim, num_tags, embeddings=embeddings).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    tag_counts = Counter()
    for _, tags in train_dataset:
        tag_counts.update(tags.tolist())
    total = sum(tag_counts.values())
    weights = [1.0 - (tag_counts.get(i, 0) / total) for i in range(num_tags)]
    weights = torch.tensor(weights, dtype=torch.float).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=pad_token_id)

    model = train(model, train_loader, val_loader, optimizer, loss_fn, device)

    print("[Final Test Evaluation]")
    evaluate(model, test_loader, device)
