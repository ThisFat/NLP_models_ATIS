import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

import random



def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


with open('data/word2idx.json', 'r', encoding='utf-8') as f:
    word2idx = json.load(f)


with open('data/template_dict.json', 'r', encoding='utf-8') as f:
    template2id = json.load(f)
id2template = {v: k for k, v in template2id.items()}

pad_token_id = word2idx["<pad>"]
embeddings = np.load("data/embeddings.npy")
embed_dim = embeddings.shape[1]


class ClassificationDataset(Dataset):
    def __init__(self, path, split="train", split_type="question"):
        with open(path, 'r') as f:
            all_data = json.load(f)
        assert split_type in ["question", "query"], "split_type must be 'question' or 'query'"
        split_key = f"{split_type}_split"
        self.data = [item for item in all_data if item.get(split_key) == split]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        input_ids = torch.tensor(item['input_ids'], dtype=torch.long)
        label = torch.tensor(item['label'], dtype=torch.long)
        return input_ids, label


class LinearTemplateClassifier(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_classes, embeddings=None):
        super(LinearTemplateClassifier, self).__init__()
        if embeddings is not None:
            self.embedding = nn.Embedding.from_pretrained(torch.FloatTensor(embeddings), freeze=False)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, input_ids):
        embedded = self.embedding(input_ids)  # (batch_size, seq_len, embedding_dim)
        attention_mask = (input_ids != pad_token_id).float()
        masked_embed = embedded * attention_mask.unsqueeze(-1)
        sent_repr = masked_embed.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True)
        logits = self.fc(sent_repr)
        return logits

def evaluate(model, dataloader, device, id2template=None, show_examples=5):
    model.eval()
    correct = 0
    total = 0
    shown = 0
    with torch.no_grad():
        for input_ids, labels in dataloader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            logits = model(input_ids)
            preds = torch.argmax(logits, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

            
            if id2template and shown < show_examples:
                for i in range(min(len(labels), show_examples - shown)):
                    pred_id = preds[i].item()
                    true_id = labels[i].item()
                    print(f"\nExample {shown+1}:")
                    print(f"[PRED] {pred_id}: {id2template.get(pred_id, '[UNK]')}")
                    print(f"[TRUE] {true_id}: {id2template.get(true_id, '[UNK]')}")
                    print("—" * 40)
                    shown += 1

    acc = correct / total if total > 0 else 0.0
    print(f"[Eval] Accuracy: {acc:.4f}")
    return acc


if __name__ == "__main__":
    path = "data/classification_data.json"
    train_dataset = ClassificationDataset(path, split="train", split_type="question")
    val_dataset = ClassificationDataset(path, split="dev", split_type="question")
    test_dataset = ClassificationDataset(path, split="test", split_type="question")

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)
    test_loader = DataLoader(test_dataset, batch_size=32)

    num_classes = max(template2id.values()) + 1
    vocab_size = len(word2idx)

    model = LinearTemplateClassifier(vocab_size, embed_dim, num_classes, embeddings=embeddings).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0
    patience = 15
    patience_counter = 0
    num_epochs = 100

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        for input_ids, labels in train_loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(input_ids)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"[Train] Epoch {epoch+1}: Loss = {total_loss:.4f}")
        acc = evaluate(model, val_loader, device, id2template=id2template)
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), "best_model.pt")
            patience_counter = 0
            print("[Info] Model improved and saved.")
        else:
            patience_counter += 1
            print(f"[Info] No improvement. Patience {patience_counter}/{patience}")
            if patience_counter >= patience:
                print("[Early Stopping] Stopping training early.")
                break

    print("[Final Evaluation on Test Set]")
    model.load_state_dict(torch.load("best_model.pt"))
    evaluate(model, test_loader, device, id2template=id2template)
