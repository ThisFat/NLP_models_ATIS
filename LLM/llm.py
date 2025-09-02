from retriever import SQLRetriever
from transformers import pipeline, AutoTokenizer
import re
import torch
import json
from tqdm import tqdm


SPILIT_TYPE = "question"
K = 5
STRATEGY = "random"

print(f"Using {K} examples for retrieval and {STRATEGY} strategy.")

retriever = SQLRetriever(split="train", split_type=SPILIT_TYPE, data_path="data/atis.json")

def extract_split_pairs(path, split="test", split_type="question"):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    pairs = []
    skey = f"{split_type}-split"

    for entry in data:
        template_sql = min(entry["sql"], key=len)
        for sent in entry["sentences"]:
            question = sent["text"]
            this_split = sent.get(skey, entry.get(skey))
            if this_split != split:
                continue
            current_sql = template_sql
            for ph, val in sent["variables"].items():
                question = question.replace(ph, val)
                
            for ph, val in sent["variables"].items():
                current_sql = current_sql.replace(ph, val)

            pairs.append({"question": question, "gold_sql": current_sql})

    print(f"Extracted {len(pairs)} {split} question-SQL pairs.")
    return pairs

test_set = extract_split_pairs("data/atis.json", split="test", split_type=SPILIT_TYPE)

model_id = "meta-llama/Llama-3.2-3B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_id)
pipe = pipeline(
    "text-generation",
    model=model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    pad_token_id=tokenizer.eos_token_id,
)



preds = []
golds = []

for data in tqdm(test_set, desc="Generating SQL queries"):
    user_query = data["question"]
    gold_sql = data["gold_sql"]

    examples = retriever.retrieve_examples(user_query, k=K, strategy=STRATEGY)
    prompt = retriever.build_prompt(examples)

    prompt_text = (
        "You are an expert SQL assistant. Given a user question in natural language, "
        "you ONLY output the corresponding SQL query as the final answer, and nothing else.\n\n"
        + prompt +
        f"User Question: {user_query}\nSQL (only provide the SQL code, no explanation, no comments):"
    )

    outputs = pipe(prompt_text, max_new_tokens=256)
    generated_text = outputs[0]['generated_text']

    user_part = re.split(r"User Question:", generated_text, flags=re.IGNORECASE)[-1]

    match = re.search(r"(SELECT[\s\S]*?;)", user_part, re.IGNORECASE)

    if match:
        sql_code = match.group(1).strip()
    else:
        match = re.search(r"(SELECT[\s\S]*)", user_part, re.IGNORECASE)
        sql_code = match.group(1).strip() if match else user_part.strip()

    preds.append(sql_code)
    golds.append(gold_sql)

correct = sum(p == g for p, g in zip(preds, golds))
total = len(golds)
accuracy = correct / total if total > 0 else 0.0

print(f"Accuracy: {accuracy:.4%}")


results = []
for data, pred, gold in zip(test_set, preds, golds):
    results.append({
        "question": data["question"],
        "pred_sql": pred,
        "gold_sql": gold
    })


with open(f"llm_results_{K}_{SPILIT_TYPE}_{STRATEGY}.json", "w", encoding="utf-8") as fout:
    json.dump(results, fout, ensure_ascii=False, indent=2)

print(f"Saved {len(results)} results to llm_results.json")
