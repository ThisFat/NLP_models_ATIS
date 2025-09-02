import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm

from cus_dataset import Seq2SQLDataset
from generation_lstm_model import Bert2LSTM  

@torch.no_grad()
def evaluate(model, loader, tokenizer, device, max_gen_len=512):
    model.eval()
    correct = 0
    total = 0

    pad_token_id = tokenizer.pad_token_id
    cls_token_id = tokenizer.cls_token_id
    sep_token_id = tokenizer.sep_token_id

    for input_ids, attention_mask, labels in tqdm(loader, desc="Evaluating"):
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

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
            gold_ids = [pad_token_id if t == -100 else t for t in labels[i].cpu().tolist()]
            gold_sql = tokenizer.decode(gold_ids, skip_special_tokens=True).strip()
            if pred_sql == gold_sql:
                correct += 1
            total += 1

    acc = correct / total if total > 0 else 0.0
    print(f"Strict-match Accuracy: {correct}/{total} = {acc:.2%}")
    return acc


if __name__ == "__main__":
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    MODEL_NAME = "bert-base-uncased"
    CHECKPOINT = "bert2lstm_best_model.pth"
    SPLIT_TYPE = "question"
    MAX_INPUT_LEN = 128
    MAX_TARGET_LEN = 512
    BATCH_SIZE = 8

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    test_ds = Seq2SQLDataset(
        path="data/atis.json",
        split="test",
        split_type=SPLIT_TYPE,
        tokenizer_name=MODEL_NAME,
        max_input_len=MAX_INPUT_LEN,
        max_target_len=MAX_TARGET_LEN
    )
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = Bert2LSTM(MODEL_NAME, tokenizer.vocab_size, 512, 1).to(DEVICE)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))

    evaluate(model, test_loader, tokenizer, DEVICE, max_gen_len=MAX_TARGET_LEN)
