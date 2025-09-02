import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from transformers import AutoModel
from torch.optim import AdamW
from cus_dataset import Seq2SQLDataset
from tqdm import tqdm
import random
import textwrap
from torch.cuda.amp import autocast, GradScaler

class Bert2LSTM(nn.Module):
    def __init__(self, bert_name, vocab_size, lstm_hidden_size, lstm_num_layers):
        super(Bert2LSTM, self).__init__()
        self.bert = AutoModel.from_pretrained(bert_name)
        self.lstm_hidden_size = lstm_hidden_size

        self.hidden_proj = nn.Linear(self.bert.config.hidden_size, lstm_hidden_size)
        
        self.decoder_embedding = nn.Embedding(vocab_size, lstm_hidden_size)
        self.lstm = nn.LSTM(
            input_size=lstm_hidden_size,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            batch_first=True,
        )
        self.fc_out = nn.Linear(lstm_hidden_size, vocab_size)
        
    def forward(self, input_ids, attention_mask, decoder_input_ids):
        encoder_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        encoder_hidden_state = encoder_outputs.last_hidden_state  
        pooled_hidden = encoder_hidden_state[:, 0, :]  
        
        h0 = torch.tanh(self.hidden_proj(pooled_hidden)).unsqueeze(0) 
        c0 = torch.zeros_like(h0)  
        
        embedded = self.decoder_embedding(decoder_input_ids)  
        lstm_out, _ = self.lstm(embedded, (h0, c0))  
        
        logits = self.fc_out(lstm_out)  
        
        return logits

@torch.no_grad()
def sample_preview(model, dataset, tokenizer, device, K=3, max_gen_len=512):
    model.eval()
    print("\n" + "Sample Preview " + "—" * 40)
    for idx in random.sample(range(len(dataset)), K):
        ex = dataset.samples[idx]
        filled = ex["text"]
        for ph, val in ex["vars"].items():
            filled = filled.replace(ph, val)
        gold_sql = ex["template"]
        for ph, val in ex["vars"].items():
            gold_sql = gold_sql.replace(ph, val)
        
        enc = tokenizer(
            filled,
            padding="max_length",
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)
        
        decoder_input_ids = torch.full((1, 1), tokenizer.cls_token_id, device=device)
        outputs = []
        
        for _ in range(max_gen_len):
            logits = model(enc.input_ids, enc.attention_mask, decoder_input_ids)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            outputs.append(next_token.item())
            decoder_input_ids = torch.cat([decoder_input_ids, next_token], dim=1)
            if next_token.item() == tokenizer.sep_token_id:
                break
        
        pred_sql = tokenizer.decode(outputs, skip_special_tokens=True).strip()
        
        print("\n" + "─" * 60)
        print("NL (filled):", filled)
        print("\nGold SQL:")
        print(textwrap.indent(gold_sql, "  "))
        print("\nPred SQL:")
        print(textwrap.indent(pred_sql, "  "))
    print("─" * 60 + "\n")


@torch.no_grad()
def evaluate(model, loader, tokenizer, device, max_gen_len=512):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    pad_token_id = tokenizer.pad_token_id
    cls_token_id = tokenizer.cls_token_id
    sep_token_id = tokenizer.sep_token_id
    vocab_size = tokenizer.vocab_size

    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=pad_token_id)

    for input_ids, attention_mask, labels in tqdm(loader, desc="eval"):
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        decoder_input_ids = labels[:, :-1]
        decoder_labels = labels[:, 1:]
        logits = model(input_ids, attention_mask, decoder_input_ids)
        loss = loss_fn(logits.view(-1, vocab_size), decoder_labels.reshape(-1))
        total_loss += loss.item()


        batch_size = input_ids.size(0)
        generated = torch.full((batch_size, 1), cls_token_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_gen_len):
            logits = model(input_ids, attention_mask, generated)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)

            finished |= next_token.squeeze(1) == sep_token_id
            if finished.all():
                break

        for i in range(batch_size):
            pred_sql = tokenizer.decode(generated[i], skip_special_tokens=True).strip()
            gold_sql_ids = labels[i].cpu().tolist()
            gold_sql_ids = [pad_token_id if t == -100 else t for t in gold_sql_ids]
            gold_sql = tokenizer.decode(gold_sql_ids, skip_special_tokens=True).strip()
            if pred_sql == gold_sql:
                correct += 1
            total += 1

    return total_loss / len(loader), correct / total



if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    MODEL_NAME = "bert-base-uncased"
    BATCH_SIZE = 16
    EPOCHS = 200
    MAX_INPUT_LEN = 128
    MAX_TARGET_LEN = 512
    PATIENCE = 5
    SPLIT_TYPE = "question" 

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    
    train_ds = Seq2SQLDataset('data/atis.json', 'train', SPLIT_TYPE, MODEL_NAME, MAX_INPUT_LEN, MAX_TARGET_LEN)
    dev_ds = Seq2SQLDataset('data/atis.json', 'dev', SPLIT_TYPE, MODEL_NAME, MAX_INPUT_LEN, MAX_TARGET_LEN)
    test_ds = Seq2SQLDataset('data/atis.json', 'test', SPLIT_TYPE, MODEL_NAME, MAX_INPUT_LEN, MAX_TARGET_LEN)
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
    
    vocab_size = tokenizer.vocab_size
    model = Bert2LSTM(MODEL_NAME, vocab_size, 512, 1).to(device)
    
    optimizer = AdamW([
        {'params': model.bert.parameters(), 'lr': 2e-5},
        {'params': model.lstm.parameters()},
        {'params': model.decoder_embedding.parameters()},
        {'params': model.fc_out.parameters()},
    ], lr=1e-3)
    
    scaler = GradScaler()
    best_dev_loss = float("inf")
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0.0
        
        for input_ids, attention_mask, labels in tqdm(train_loader, desc="train"):
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            decoder_input_ids = labels[:, :-1]
            decoder_labels = labels[:, 1:]
            
            optimizer.zero_grad()
            with autocast(enabled=(device.type == "cuda")):
                logits = model(input_ids, attention_mask, decoder_input_ids)
                loss_fn = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
                loss = loss_fn(logits.view(-1, vocab_size), decoder_labels.reshape(-1))
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            
            total_train_loss += loss.item()
        
        avg_train_loss = total_train_loss / len(train_loader)
        print(f"[Epoch {epoch + 1}] Train Loss: {avg_train_loss:.4f}")
        
        if (epoch + 1) % 10 == 0:
            dev_loss, dev_acc = evaluate(model, dev_loader, tokenizer, device)
            print(f"[Epoch {epoch + 1}] Dev Loss: {dev_loss:.4f} | Dev Acc: {dev_acc:.4f}")
            
            sample_preview(model, test_ds, tokenizer, device)
            
            if dev_loss < best_dev_loss:
                best_dev_loss = dev_loss
                torch.save(model.state_dict(), f"bert2lstm_best_model.pth")
                patience_counter = 0
                print(f"Best dev loss updated: {best_dev_loss:.4f}")
            else:
                patience_counter += 1
                print(f"No improvement. Patience counter: {patience_counter}/{PATIENCE}")
                if patience_counter >= PATIENCE:
                    print("Early stopping triggered.")
                    break
    
    model.load_state_dict(torch.load("bert2lstm_best_model.pth", map_location=device))
    test_loss, test_acc = evaluate(model, test_loader, tokenizer, device)
    print(f"TEST loss={test_loss:.4f} | Accuracy={test_acc * 100:.2f}%")
