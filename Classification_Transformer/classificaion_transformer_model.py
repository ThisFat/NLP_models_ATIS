import random, copy, textwrap
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoModel
from torch.optim.lr_scheduler import ReduceLROnPlateau
from cus_dataset import ClassificationDataset
from torch.optim import AdamW

class ClassificationTransformer(nn.Module):
    def __init__(self, model_name, num_tags, num_templates, freeze_model=False):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hid = self.backbone.config.hidden_size
        if freeze_model:
            for p in self.backbone.parameters(): p.requires_grad = False
        self.tag_head = nn.Linear(hid, num_tags)   
        self.tpl_head = nn.Linear(hid, num_templates)

    def forward(self, ids, msk):
        h = self.backbone(ids, attention_mask=msk).last_hidden_state  
        tag_logit = self.tag_head(h)       
        tpl_logit = self.tpl_head(h[:, 0])    
        return tag_logit, tpl_logit

tok_ce = nn.CrossEntropyLoss(reduction='none') 
tpl_ce = nn.CrossEntropyLoss()                   

def batch_loss(tag_log, tpl_log, tag_gold, tpl_gold, attn_mask):
    tok_loss = tok_ce(tag_log.reshape(-1, tag_log.size(-1)),
                      tag_gold.view(-1))           
    w = attn_mask.view(-1).float()
    tag_loss = (tok_loss * w).sum() / w.sum()        
    tpl_loss = tpl_ce(tpl_log, tpl_gold)            
    return tag_loss + tpl_loss                      

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot_loss = corr = tot = 0
    for ids, msk, tag_g, tpl_g in loader:
        ids, msk = ids.to(device), msk.to(device)
        tag_g, tpl_g = tag_g.to(device), tpl_g.to(device)
        tag_log, tpl_log = model(ids, msk)
        loss = batch_loss(tag_log, tpl_log, tag_g, tpl_g, msk)
        tot_loss += loss.item()

        tag_pred = tag_log.argmax(-1)
        tpl_pred = tpl_log.argmax(-1)
        for i in range(ids.size(0)):
            valid = msk[i].bool()
            if tpl_pred[i] == tpl_g[i] and (tag_pred[i][valid] == tag_g[i][valid]).all():
                corr += 1
        tot += ids.size(0)
    return tot_loss / len(loader), corr / tot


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
        tokens = dataset.tok.convert_ids_to_tokens(enc["input_ids"][0].cpu().tolist())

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
        pred_tpl = id2tpl[pred_tpl_id]

        pred_sql = pred_tpl
        for ph, val in pred_vars.items():
            val_sql = gold_vars.get(ph, val)
            pred_sql = pred_sql.replace(ph, val_sql)

        print("\n" + "─" * 55)
        print("NL (filled):", replaced_nl)
        print("gold vars:", gold_vars)
        print("pred vars:", pred_vars if pred_vars else "{}")
        print(f"gold tpl id : {gold_tpl_id} | pred tpl id : {pred_tpl_id}")

        print("\nGold SQL:")
        print(textwrap.indent(gold_sql, "  "))

        print("\nPred SQL:")
        print(textwrap.indent(pred_sql, "  "))

if __name__ == "__main__":
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MODEL_NAME  = "roberta-base"
    BATCH_SIZE = 16
    MAXLEN = 128
    EPOCHS = 200
    PATIENCE = 15
    SPILIT_TYPE = "question"

    train_dataset = ClassificationDataset('data/atis.json', 'train', SPILIT_TYPE, MODEL_NAME, MAXLEN)
    dev_dataset = ClassificationDataset('data/atis.json', 'dev', SPILIT_TYPE, MODEL_NAME, MAXLEN)
    test_dataset = ClassificationDataset('data/atis.json', 'test', SPILIT_TYPE, MODEL_NAME, MAXLEN)

    NUM_TAGS = len(train_dataset.tag2id)
    NUM_TEMPLATES = len(train_dataset.template2id)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)


    model = ClassificationTransformer(MODEL_NAME, NUM_TAGS, NUM_TEMPLATES).to(dev)
    optimizer = AdamW(model.parameters(), lr=2e-5)
    scheduler = ReduceLROnPlateau(optimizer, 'min', 0.5, patience=5)

    best_dev_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    for epoch in range(EPOCHS):
        model.train()
        tr_loss = 0
        for ids, msk, tag_g, tpl_g in train_loader:
            ids, msk = ids.to(dev), msk.to(dev)
            tag_g, tpl_g = tag_g.to(dev), tpl_g.to(dev)
            tag_log, tpl_log = model(ids, msk)
            loss = batch_loss(tag_log, tpl_log, tag_g, tpl_g, msk)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()
        tr_loss /= len(train_loader)

        dev_loss, dev_acc = evaluate(model, dev_loader, dev)
        sample_preview(model, train_dataset, {v:k for k,v in train_dataset.template2id.items()}, K=3)
        print(f"[Epoch {epoch+1}] Train Loss: {tr_loss:.4f} | Dev Loss: {dev_loss:.4f} | Dev Acc: {dev_acc:.4f}")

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

    test_loss, test_acc = evaluate(model, test_loader, dev)
    print(f"Test Loss: {test_loss:.4f} | Accuracy: {test_acc:.4f}")

    torch.save(best_model_state, f'classification_{SPILIT_TYPE}_transformer_best_model.pth')
    print("Best model saved as 'transformer_best_model.pth'")
