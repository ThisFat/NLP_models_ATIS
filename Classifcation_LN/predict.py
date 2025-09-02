
import json
import torch
import numpy as np
import spacy
import re
import pickle
from tqdm import tqdm
from tagging_LN import LinearTaggingClassifier
from template_LN_TFIDF import LinearTemplateClassifier


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
nlp = spacy.load("en_core_web_sm")


word2idx = json.load(open("data/word2idx.json", encoding="utf-8"))
tag2id = json.load(open("data/tag_dict.json", encoding="utf-8"))
id2tag = {v: k for k, v in tag2id.items()}
template2id = json.load(open("data/template_dict.json", encoding="utf-8"))
id2template = {v: k for k, v in template2id.items()}
default_values = json.load(open("data/default_values.json", encoding="utf-8"))

PAD_ID = word2idx["<pad>"]
UNK_ID = word2idx["<unk>"]
MAX_LEN = 128
embeddings = np.load("data/embeddings.npy")

with open("data/tfidf_vectorizer.pkl", "rb") as f:
    tfidf_vectorizer = pickle.load(f)

tag_model = LinearTaggingClassifier(len(word2idx), embeddings.shape[1], len(tag2id), embeddings=embeddings).to(device)
tag_model.load_state_dict(torch.load("best_tagging_model.pt"))
tag_model.eval()

cls_model = LinearTemplateClassifier(len(word2idx), embeddings.shape[1], len(template2id), embeddings=embeddings).to(device)
cls_model.load_state_dict(torch.load("best_model.pt"))
cls_model.eval()

with open("data/tagging_data.json", encoding="utf-8") as f:
    tagging_data = json.load(f)
with open("data/classification_data.json", encoding="utf-8") as f:
    cls_data = json.load(f)

text2template = {
    item["original_text with truth"]: (item["label"], item["ground_truth_vars"])
    for item in cls_data if item["question_split"] == "test"
}

test_data = [item for item in tagging_data if item["question_split"] == "test"]

correct = 0
template_correct = 0
tag_correct = 0
tag_total = 0
total = 0
error_count = 0
error_cases = []


def resolve_city_conflict(tags, tokens):
    vars_ = {}
    city_mentions = []
    i = 0
    while i < len(tags):
        tag = tags[i]
        if tag in ["B-city_name0", "B-city_name1"]:
            label_type = "city_name"
            entity = [tokens[i]]
            i += 1
            while i < len(tags) and tags[i].startswith("I-city_name"):
                entity.append(tokens[i])
                i += 1
            city_mentions.append(" ".join(entity))
        else:
            i += 1
    seen = set()
    unique = []
    for city in city_mentions:
        if city not in seen:
            unique.append(city)
            seen.add(city)
    if len(unique) >= 1:
        vars_["city_name0"] = unique[0]
    if len(unique) >= 2:
        vars_["city_name1"] = unique[1]
    return vars_



for item in tqdm(test_data, desc="🟢 Evaluating test samples"):
    original_text = item["original_text"]
    original_text_with_vars = item.get("original_text_with_vars", original_text)

    tokens_cls = [t.text for t in nlp(original_text_with_vars.lower())]
    input_ids_cls = [word2idx.get(t, UNK_ID) for t in tokens_cls]
    input_ids_cls = input_ids_cls[:MAX_LEN] + [PAD_ID] * max(0, MAX_LEN - len(input_ids_cls))
    input_tensor_cls = torch.tensor([input_ids_cls], dtype=torch.long).to(device)

    tfidf_vec = tfidf_vectorizer.transform([" ".join(tokens_cls)]).toarray()
    if tfidf_vec.shape[1] < 1000:
        tfidf_vec = np.pad(tfidf_vec, ((0, 0), (0, 1000 - tfidf_vec.shape[1])))
    tfidf_tensor = torch.tensor(tfidf_vec, dtype=torch.float).to(device)

    tokens = [t.text for t in nlp(original_text.lower())]
    input_ids = [word2idx.get(t, UNK_ID) for t in tokens]
    input_ids_pad = input_ids[:MAX_LEN] + [PAD_ID] * max(0, MAX_LEN - len(input_ids))
    input_tensor = torch.tensor([input_ids_pad], dtype=torch.long).to(device)

    with torch.no_grad():
        logits = cls_model(input_tensor_cls, tfidf_tensor)
        pred_template_id = torch.argmax(logits, dim=1).item()
        template_sql = id2template[pred_template_id]

    with torch.no_grad():
        logits = tag_model(input_tensor)
        pred_tags_batch = torch.argmax(logits, dim=-1)  # (1, L)
        pred_tags = pred_tags_batch[0][:len(tokens)].tolist()

    var_dict = resolve_city_conflict([id2tag[t] for t in pred_tags], tokens)


    all_vars = list(set(re.findall(r'\b[a-z_]+[0-9]+\b', template_sql)))
    final_sql = template_sql
    for var in all_vars:
        value = var_dict.get(var, default_values.get(var, "UNK"))
        final_sql = re.sub(rf'\b{re.escape(var)}\b', f"'{value}'", final_sql)

    true_template_entry = text2template.get(original_text, None)
    if true_template_entry is None:
        continue

    true_template_id, ground_truth_vars = true_template_entry
    true_template = id2template[true_template_id]
    true_sql = true_template

    used_vars = {}
    for var, val in ground_truth_vars.items():
        val_tokens = [t.text.lower() for t in nlp(val)]
        text_tokens = [t.text.lower() for t in nlp(original_text)]
        if any(" ".join(text_tokens[i:i + len(val_tokens)]) == " ".join(val_tokens)
               for i in range(len(text_tokens) - len(val_tokens) + 1)):
            used_vars[var] = val
        else:
            used_vars[var] = default_values.get(var, "UNK")

    for var in all_vars:
        value = used_vars.get(var, default_values.get(var, "UNK"))
        true_sql = re.sub(rf'\b{re.escape(var)}\b', f"'{value}'", true_sql)

    if pred_template_id == true_template_id:
        template_correct += 1
    tag_correct += sum([1 for t1, t2 in zip(pred_tags, item["tag_ids"][:len(pred_tags)]) if t1 == t2])
    tag_total += len(pred_tags)

    def normalize(sql):
        return re.sub(r"\s+", " ", sql.strip().lower())

    if normalize(final_sql) == normalize(true_sql):
        correct += 1
    total += 1
    if pred_template_id == true_template_id and normalize(final_sql) != normalize(true_sql):
        error_cases.append({
            "text": original_text,
            "pred_template_id": pred_template_id,
            "true_template_id": true_template_id,
            "pred_tags": [id2tag[t] for t in pred_tags],
            "extracted_vars": var_dict,
            "pred_sql": final_sql,
            "true_sql": true_sql
        })
        error_count += 1
        if error_count < 20:
            print("=" * 50)
            print(f"[ERROR SAMPLE {error_count}]")
            print(f"Text: {original_text}")
            print(f"Predicted Template ID: {pred_template_id}")
            print(f"True Template ID: {true_template_id}")
            print(f"Predicted Tags: {[id2tag[t] for t in pred_tags]}")
            print(f"Extracted Vars: {var_dict}")
            print(f"Pred SQL: {final_sql}")
            print(f"True SQL: {true_sql}")
            print("=" * 50)

with open("error_cases_output3.json", "w", encoding="utf-8") as f:
    json.dump(error_cases, f, indent=2, ensure_ascii=False)

print(f"✅ FINAL SQL Accuracy: {correct}/{total} = {correct/total:.4f}")
print(f"📊 Template Classification Accuracy: {template_correct}/{total} = {template_correct/total:.4f}")
print(f"📊 Tagging Accuracy: {tag_correct}/{tag_total} = {tag_correct/tag_total:.4f}")
