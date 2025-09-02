import torch
from torch.utils.data import DataLoader
from transformers import T5ForConditionalGeneration, T5Tokenizer
from tqdm import tqdm

from cus_dataset import Seq2SQLDataset  

@torch.no_grad()
def evaluate(model, loader, tokenizer, device, max_gen_len=512):
    model.eval()
    correct = 0
    total = 0

    for input_ids, attention_mask, labels in tqdm(loader, desc="Evaluating"):
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)

        gen_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=max_gen_len,
            num_beams=4,
            early_stopping=True,
        )

        for i in range(input_ids.size(0)):
            pred_sql = tokenizer.decode(
                gen_ids[i], skip_special_tokens=True
            ).strip()

            gold_ids = [
                tokenizer.pad_token_id if t == -100 else t 
                for t in labels[i].cpu().tolist()
            ]

            gold_sql = tokenizer.decode(
                gold_ids, skip_special_tokens=True
            ).strip()

            if pred_sql == gold_sql:
                correct += 1
            total += 1

    acc = correct / total if total > 0 else 0.0
    print(f"Strict-match Accuracy: {correct}/{total} = {acc:.2%}")
    return acc


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_NAME = "t5-base"
CHECKPOINT = "generation_query_t5_best_model.pth"      
SPLIT_TYPE = "query"              
BATCH_SIZE = 8
MAX_INPUT_LEN = 128
MAX_TARGET_LEN = 512

test_ds = Seq2SQLDataset(
    path="data/atis.json",
    split="test",
    split_type=SPLIT_TYPE,
    tokenizer_name=MODEL_NAME,
    max_input_len=MAX_INPUT_LEN,
    max_target_len=MAX_TARGET_LEN
)

test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

tokenizer = T5Tokenizer.from_pretrained(MODEL_NAME)
model = T5ForConditionalGeneration.from_pretrained(MODEL_NAME)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.to(DEVICE)

evaluate(model, test_loader, tokenizer, DEVICE, max_gen_len=MAX_TARGET_LEN)


