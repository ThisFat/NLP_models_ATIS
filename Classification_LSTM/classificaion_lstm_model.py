import copy
import random
import textwrap

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from transformers import AutoModel
from cus_dataset import ClassificationDataset


class ClassificationLSTM(nn.Module):
    def __init__(self, model_name, hidden_dim, num_tags, num_templates, freeze_model=False):
        super().__init__()

        self.bert = AutoModel.from_pretrained(model_name)
        bert_output_dim = self.bert.config.hidden_size  

        if freeze_model:
            for param in self.bert.parameters():
                param.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=bert_output_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False
        )

        self.tag_classifier = nn.Linear(hidden_dim, num_tags)

        self.template_classifier = nn.Linear(hidden_dim, num_templates)

    def forward(self, input_ids, attention_mask):
        bert_outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        bert_hidden_states = bert_outputs.last_hidden_state 

        lengths = attention_mask.sum(dim=1)  

        packed_embeds = pack_padded_sequence(
            bert_hidden_states,
            lengths.cpu(),         
            batch_first=True,
            enforce_sorted=False  
        )

        packed_output, (h_n, c_n) = self.lstm(packed_embeds)

        lstm_out, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=input_ids.size(1)  
        )

        tag_logits = self.tag_classifier(lstm_out) 

        batch_size = input_ids.size(0)
        idx = (lengths - 1).view(batch_size, 1, 1).expand(-1, 1, lstm_out.size(2))  
        last_hidden = lstm_out.gather(1, idx).squeeze(1) 

        template_logits = self.template_classifier(last_hidden)  

        return tag_logits, template_logits


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    MODEL_NAME = "bert-base-uncased"
    HIDDEN_DIM = 256
    BATCH_SIZE = 16
    EPOCHS = 200
    MAX_LEN = 128
    PATIENCE = 15 
    SPLIT_TYPE = "question" 

    train_dataset = ClassificationDataset(
        path='data/atis.json',
        split="train",
        split_type=SPLIT_TYPE,
        tokenizer_name=MODEL_NAME,
        max_len=MAX_LEN
    )
    
    dev_dataset = ClassificationDataset(
        path='data/atis.json',
        split="dev",
        split_type=SPLIT_TYPE,
        tokenizer_name=MODEL_NAME,
        max_len=MAX_LEN
    )

    test_dataset = ClassificationDataset(
        path='data/atis.json',
        split="test",
        split_type=SPLIT_TYPE,
        tokenizer_name=MODEL_NAME,
        max_len=MAX_LEN
    )

    NUM_TAGS = len(train_dataset.tag2id)
    NUM_TEMPLATES = len(train_dataset.template2id)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    model = ClassificationLSTM(
        model_name=MODEL_NAME,
        hidden_dim=HIDDEN_DIM,
        num_tags=NUM_TAGS,
        num_templates=NUM_TEMPLATES,
        freeze_model=False
    ).to(device)

    tag_loss_fn = nn.CrossEntropyLoss(reduction="none")
    template_loss_fn = nn.CrossEntropyLoss()

    optimizer = AdamW(model.parameters(), lr=2e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_dev_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    def sample_preview(model, dataset, id2tpl: dict[int, str], K: int = 3):
        model.eval()
        device = next(model.parameters()).device
        idxs = random.sample(range(len(dataset)), K)

        for idx in idxs:
            raw = dataset.samples[idx]["text"]
            gold_vars = dataset.samples[idx]["vars"]
            gold_tpl = dataset.samples[idx]["template"]
            gold_tpl_id = dataset.template2id[gold_tpl]

            replaced_nl = raw
            for ph, val in gold_vars.items():
                replaced_nl = replaced_nl.replace(ph, val)

            gold_sql = gold_tpl
            for ph, val in gold_vars.items():
                gold_sql = gold_sql.replace(ph, val)

            enc = dataset.tok(
                replaced_nl,
                add_special_tokens=True,
                padding="max_length",
                truncation=True,
                max_length=dataset.max_len,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                tag_logits, tmpl_logits = model(enc["input_ids"], enc["attention_mask"])

            tag_ids = tag_logits.argmax(-1)[0].cpu().tolist()
            tokens  = dataset.tok.convert_ids_to_tokens(enc["input_ids"][0].cpu().tolist())

            pred_vars, cur, buf = {}, None, []
            for tok, tid, m in zip(tokens, tag_ids, enc["attention_mask"][0]):
                if not m:
                    continue
                tag = dataset.id2tag[tid]
                if tag == "O":
                    if cur:
                        pred_vars[cur] = dataset.tok.convert_tokens_to_string(buf).strip().upper()
                    cur, buf = None, []
                elif tag.startswith("B-"):
                    if cur:
                        pred_vars[cur] = dataset.tok.convert_tokens_to_string(buf).strip().upper()
                    cur, buf = tag[2:], [tok]
                elif tag.startswith("I-") and cur:
                    buf.append(tok)
            if cur and buf:
                pred_vars[cur] = dataset.tok.convert_tokens_to_string(buf).strip().upper()

            pred_tpl_id = tmpl_logits.argmax(-1).item()
            pred_tpl    = id2tpl[pred_tpl_id]

            pred_sql = pred_tpl
            for ph, val in pred_vars.items():
                val_sql = gold_vars.get(ph, val)
                pred_sql = pred_sql.replace(ph, val_sql)

            print("\n" + "─" * 55)
            print("NL (filled) :", replaced_nl)
            print("gold vars :", gold_vars)
            print("pred vars :", pred_vars if pred_vars else "{}")
            print(f"gold tpl id : {gold_tpl_id} | pred tpl id : {pred_tpl_id}")

            print("\nGold SQL:")
            print(textwrap.indent(gold_sql, "  "))

            print("\nPred SQL:")
            print(textwrap.indent(pred_sql, "  "))


    def evaluate(model, dataloader):
        model.eval()
        total_loss = 0
        correct_all = 0
        total_samples = 0

        with torch.no_grad():
            for input_ids, attention_mask, tag_labels, template_label in dataloader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                tag_labels = tag_labels.to(device)
                template_label = template_label.to(device)

                tag_logits, template_logits = model(input_ids, attention_mask)

                tag_logits_flat = tag_logits.view(-1, NUM_TAGS)
                tag_labels_flat = tag_labels.view(-1)
                loss_tok = tag_loss_fn(tag_logits_flat, tag_labels_flat)

                mask_flat = attention_mask.view(-1).float()
                loss_tag = (loss_tok * mask_flat).sum() / mask_flat.sum()


                loss_template = template_loss_fn(template_logits, template_label)

                loss = loss_tag + loss_template
                total_loss += loss.item()

                tag_preds = tag_logits.argmax(dim=-1)   
                template_preds = template_logits.argmax(dim=-1) 

                batch_size = input_ids.size(0)

                for i in range(batch_size):
                    mask = attention_mask[i].bool() 

                    tag_correct = (tag_preds[i][mask] == tag_labels[i][mask]).all().item()
                    template_correct = (template_preds[i] == template_label[i]).item()

                    if tag_correct and template_correct:
                        correct_all += 1

                total_samples += batch_size

        avg_loss = total_loss / len(dataloader)
        strict_acc = correct_all / total_samples

        return avg_loss, strict_acc


    for epoch in range(EPOCHS):
        model.train()
        total_train_loss = 0

        for input_ids, attention_mask, tag_labels, template_label in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            tag_labels = tag_labels.to(device)
            template_label = template_label.to(device)

            optimizer.zero_grad()
            tag_logits, template_logits = model(input_ids, attention_mask)

            tag_logits_flat = tag_logits.view(-1, NUM_TAGS)
            tag_labels_flat = tag_labels.view(-1)
            loss_tok = tag_loss_fn(tag_logits_flat, tag_labels_flat)

            mask_flat = attention_mask.view(-1).float()
            loss_tag = (loss_tok * mask_flat).sum() / mask_flat.sum()

            loss_template = template_loss_fn(template_logits, template_label)

            loss = loss_tag + loss_template
            loss.backward()
            optimizer.step()

            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)

        dev_loss, dev_acc = evaluate(model, dev_loader)
        id2tpl = {v: k for k, v in train_dataset.template2id.items()}
        sample_preview(model, test_dataset, id2tpl=id2tpl, K=3)

        print(f"[Epoch {epoch+1}] Train Loss: {avg_train_loss:.4f} | Dev Loss: {dev_loss:.4f} | Dev Acc: {dev_acc:.4f}")

        scheduler.step(dev_loss)

        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            print(f"Best dev loss updated: {best_dev_loss:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement. Patience counter: {patience_counter}/{PATIENCE}")

        if patience_counter >= PATIENCE:
            print("Early stopping triggered!")
            break

    model.load_state_dict(best_model_state)

    test_loss, test_acc = evaluate(model, test_loader)
    print(f"Test Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f}")

    torch.save(best_model_state, f'classification_{SPLIT_TYPE}_lstm_best_model.pth')
    print("Best model saved as 'lstm_best_model.pth'")