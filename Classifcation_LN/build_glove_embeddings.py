import numpy as np
import json


glove_path = "data/glove.6B.100d.txt"
output_embed_path = "data/embeddings.npy"
output_word2idx_path = "data/word2idx.json"
embed_dim = 100

word2idx = {
    "<pad>": 0,
    "<unk>": 1
}
embeddings = [
    np.zeros(embed_dim),                     
    np.random.normal(scale=0.6, size=embed_dim)  
]


with open(glove_path, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) != embed_dim + 1:
            continue
        word = parts[0].lower()
        vec = np.array(parts[1:], dtype=np.float32)
        if word not in word2idx:
            word2idx[word] = len(word2idx)
            embeddings.append(vec)


np.save(output_embed_path, np.array(embeddings))
with open(output_word2idx_path, "w", encoding="utf-8") as f:
    json.dump(word2idx, f, ensure_ascii=False, indent=2)

print(f"✅ lenth: {len(word2idx)}")
print(f"✅ word shape: {np.array(embeddings).shape}")
