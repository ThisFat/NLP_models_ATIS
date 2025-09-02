
import json
import spacy
import re
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
import numpy as np

nlp = spacy.load("en_core_web_sm")


data_list = json.load(open("data/atis.json", encoding="utf-8"))
word2idx = json.load(open("data/word2idx.json", encoding="utf-8"))
MAX_LEN = 128
PAD_ID = word2idx["<pad>"]
UNK_ID = word2idx["<unk>"]

classification_data = []
tagging_data = []
template_to_id = {}
variable_set = set()
template_id_counter = 0

for entry in data_list:
    sql_list = entry.get("sql", [])
    sentences = entry.get("sentences", [])
    query_split = entry.get("query-split")

    if not sql_list or not sentences:
        continue

    shortest_sql = min(sql_list, key=len)
    if shortest_sql not in template_to_id:
        template_to_id[shortest_sql] = template_id_counter
        template_id_counter += 1
    template_id = template_to_id[shortest_sql]

    for sent in sentences:
        question_split = sent["question-split"]
        original_text_with_vars = sent["text"]
        variables = sent.get("variables", {})

        restored_text = original_text_with_vars
        for var, val in variables.items():
            pattern = rf'\b{re.escape(var)}\b'
            restored_text = re.sub(pattern, val, restored_text)

        tokens = [token.text for token in nlp(restored_text)]
        tag_labels = ["O"] * len(tokens)
        used = [False] * len(tokens)

        for var, val in variables.items():
            val_tokens = [token.text for token in nlp(val)]

            for i in range(len(tokens) - len(val_tokens) + 1):
                if tokens[i:i + len(val_tokens)] == val_tokens and not any(used[i:i + len(val_tokens)]):
                    tag_labels[i] = f"B-{var}"
                    for j in range(1, len(val_tokens)):
                        tag_labels[i + j] = f"I-{var}"
                    for j in range(len(val_tokens)):
                        used[i + j] = True
                    variable_set.add(f"B-{var}")
                    variable_set.add(f"I-{var}")

        input_ids = [word2idx.get(tok.lower(), UNK_ID) for tok in tokens]
        pad_len = MAX_LEN - len(input_ids)
        input_ids = input_ids[:MAX_LEN] + [PAD_ID] * max(0, pad_len)
        tag_labels = tag_labels[:MAX_LEN] + ["O"] * max(0, pad_len)

        tagging_data.append({
            "input_ids": input_ids,
            "tags": tag_labels,
            "question_split": question_split,
            "query_split": query_split,
            "original_text": restored_text,
            "original_text_with_vars": original_text_with_vars
        })

        tokens_cls = [token.text for token in nlp(original_text_with_vars.lower())]
        input_ids_cls = [word2idx.get(tok.lower(), UNK_ID) for tok in tokens_cls]
        input_ids_cls = input_ids_cls[:MAX_LEN] + [PAD_ID] * max(0, MAX_LEN - len(input_ids_cls))

        classification_data.append({
            "input_ids": input_ids_cls,
            "label": template_id,
            "question_split": question_split,
            "query_split": query_split,
            "original_text": original_text_with_vars,
            "original_text with truth": restored_text,
            "ground_truth_vars": variables,
        })


all_tags = sorted(variable_set | {"O"})
tag2id = {tag: i for i, tag in enumerate(all_tags)}

for item in tagging_data:
    item["tag_ids"] = [tag2id[tag] for tag in item["tags"]]
    del item["tags"]


texts_for_tfidf = [item["original_text"] for item in classification_data]
vectorizer = TfidfVectorizer(max_features=1000)
tfidf_matrix = vectorizer.fit_transform(texts_for_tfidf).toarray()
actual_dim = tfidf_matrix.shape[1]
if actual_dim < 1000:
    print(f"[Warning] TF-IDF only got {actual_dim} dims, padding to 1000")
    tfidf_matrix = np.pad(tfidf_matrix, ((0, 0), (0, 1000 - actual_dim)))

for i, item in enumerate(classification_data):
    item["tfidf"] = tfidf_matrix[i].tolist()

with open("data/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

json.dump(classification_data, open("data/classification_data.json", "w"), indent=2)
json.dump(tagging_data, open("data/tagging_data.json", "w"), indent=2)
json.dump(template_to_id, open("data/template_dict.json", "w"), indent=2)
json.dump(tag2id, open("data/tag_dict.json", "w"), indent=2)


