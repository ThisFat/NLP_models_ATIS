import random
import textwrap
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.amp import autocast, GradScaler
from transformers import T5Tokenizer, T5ForConditionalGeneration

from cus_dataset import Seq2SQLDataset 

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
            max_length=dataset.max_input_len,
            return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_length=max_gen_len,
                num_beams=4,
            )
        pred_sql = tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()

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

    for input_ids, attention_mask, labels in tqdm(loader, desc="eval"):
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        with autocast(device_type=device.type):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            total_loss += outputs.loss.item()

        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_gen_len,
            num_beams=4,
        )

        for i in range(input_ids.size(0)):
            pred_sql = tokenizer.decode(gen_ids[i], skip_special_tokens=True).strip()
            gold_ids = labels[i].cpu().tolist()
            gold_ids = [tokenizer.pad_token_id if t == -100 else t
                        for t in gold_ids]
            gold_sql = tokenizer.decode(gold_ids, skip_special_tokens=True).strip()
            if pred_sql == gold_sql:
                correct += 1
            total += 1

    return total_loss / len(loader), correct / total


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    MODEL_NAME = "t5-base"
    BATCH_SIZE = 16
    EPOCHS = 200
    MAX_INPUT_LEN = 128
    MAX_TARGET_LEN = 512
    PATIENCE = 2
    SPLIT_TYPE = "query" 

    train_ds = Seq2SQLDataset(
        path = "data/atis.json",
        split = "train",
        split_type = SPLIT_TYPE,
        tokenizer_name = MODEL_NAME,
        max_input_len = MAX_INPUT_LEN,
        max_target_len = MAX_TARGET_LEN
    )

    dev_ds = Seq2SQLDataset(
        path = "data/atis.json",
        split = "dev", 
        split_type = SPLIT_TYPE,
        tokenizer_name = MODEL_NAME,
        max_input_len = MAX_INPUT_LEN,
        max_target_len = MAX_TARGET_LEN
    )

    test_ds = Seq2SQLDataset(
        path = "data/atis.json",
        split = "test", 
        split_type = SPLIT_TYPE,
        tokenizer_name = MODEL_NAME,
        max_input_len = MAX_INPUT_LEN,
        max_target_len = MAX_TARGET_LEN
    )

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=4, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=4, shuffle=False)

    tokenizer = T5Tokenizer.from_pretrained("t5-base")
    model = T5ForConditionalGeneration.from_pretrained("t5-base").to(device)

    optimizer = AdamW(model.parameters(), lr=3e-5)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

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

            optimizer.zero_grad()
            with autocast(device_type=device.type):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )
                loss = outputs.loss

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)   
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_train_loss += loss.item()
        
        avg_train_loss = total_train_loss / len(train_loader)

        print(f"[Epoch {epoch+1}] Train Loss: {avg_train_loss:.4f}")

        if (epoch + 1) % 5 == 0:
            dev_loss, dev_acc = evaluate(model, dev_loader, tokenizer, device)
            print(f"[Epoch {epoch+1}] Dev Loss: {dev_loss:.4f} | Dev Acc: {dev_acc:.4f}")

            scheduler.step(dev_loss)
            sample_preview(model, test_ds, tokenizer, device, K=3, max_gen_len=512)

            if dev_loss < best_dev_loss:
                best_dev_loss = dev_loss
                torch.save(model.state_dict(), f"generation_{SPLIT_TYPE}_t5_best_model.pth")
                patience_counter = 0 
                print(f"Best dev loss updated: {best_dev_loss:.4f}")
            else:
                patience_counter += 1
                print(f"No improvement. Patience counter: {patience_counter}/{PATIENCE}")
                if patience_counter >= PATIENCE:
                    print("Early stopping triggered.")
                    break

    model.load_state_dict(torch.load(f"generation_{SPLIT_TYPE}_t5_best_model.pth", map_location=device))

    test_loss, test_acc = evaluate(model, test_loader, tokenizer, device)
    print(f"TEST loss={test_loss:.4f} | Accuracy:{test_acc * 100:.2f}%")

