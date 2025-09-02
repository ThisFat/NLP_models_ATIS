
import json
from collections import defaultdict, Counter
from tqdm import tqdm


with open("data/word2idx.json", encoding="utf-8") as f:
    word2idx = json.load(f)
idx2word = {int(v): k for k, v in word2idx.items()}

with open("data/tag_dict.json", encoding="utf-8") as f:
    tag2id = json.load(f)
id2tag = {v: k for k, v in tag2id.items()}


with open("data/tagging_data.json", encoding="utf-8") as f:
    data = json.load(f)

var_counter = defaultdict(Counter)

for item in tqdm(data, desc="🔍 统计中"):
    if item["question_split"] != "train":
        continue

    tag_ids = item["tag_ids"]
    input_ids = item["input_ids"]

    current_var = None
    current_tokens = []

    for tok_id, tag_id in zip(input_ids, tag_ids):
        if tok_id == word2idx["<pad>"]:
            break
        word = idx2word.get(tok_id, "<unk>")
        tag = id2tag.get(tag_id, "O")

        if word == "<unk>":
            continue  

        if tag == "O":
            if current_var:
                var_counter[current_var][" ".join(current_tokens)] += 1
                current_var = None
                current_tokens = []
        elif tag.startswith("B-"):
            if current_var:
                var_counter[current_var][" ".join(current_tokens)] += 1
            current_var = tag[2:]
            current_tokens = [word]
        elif tag.startswith("I-") and current_var:
            current_tokens.append(word)

    if current_var:
        var_counter[current_var][" ".join(current_tokens)] += 1

default_values = {
    var: counter.most_common(1)[0][0]
    for var, counter in var_counter.items() if len(counter) > 0
}


with open("data/default_values.json", "w", encoding="utf-8") as f:
    json.dump(default_values, f, indent=2)


for k, v in default_values.items():
    print(f"{k}: '{v}'")
