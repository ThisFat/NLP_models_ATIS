import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from collections import Counter
import re

class Vocabulary:
    def __init__(self, freq_threshold=1):
        self.itos = {0: "<PAD>", 1: "<SOS>", 2: "<EOS>", 3: "<UNK>"}
        self.stoi = {v: k for k, v in self.itos.items()}
        self.freq_threshold = freq_threshold

    def __len__(self):
        return len(self.itos)

    def build_vocabulary(self, sentence_list):
        frequencies = Counter()
        idx = len(self.itos) 

        for sentence in sentence_list:
            for word in self._tokenize_sql(sentence): 
                frequencies[word] += 1

        for word, count in frequencies.items():
            if count >= self.freq_threshold:
                if word not in self.stoi:
                    self.stoi[word] = idx
                    self.itos[idx] = word
                    idx += 1
    
    @staticmethod
    def _tokenize_sql(sql_query):
        sql_query = sql_query.lower() 
        sql_query = re.sub(r'([!"#$%&\'()*+,-./:;<=>?@[\\]^_`{|}~])', r' \1 ', sql_query)
        tokens = sql_query.split()
        return [token for token in tokens if token] 

    def numericalize(self, text):
        tokenized_text = self._tokenize_sql(text)
        return [self.stoi.get(token, self.stoi["<UNK>"]) for token in tokenized_text]


class ATISBertLSTMSeq2SeqDataset(Dataset):
    def __init__(self, json_path, split, split_type="question",
                 bert_tokenizer_name="bert-base-uncased",
                 sql_vocab=None, max_nl_len=128, max_sql_len=128,
                 build_sql_vocab=False):
        assert split in {"train", "dev", "test"}
        assert split_type in {"question", "query"}

        self.bert_tokenizer = AutoTokenizer.from_pretrained(bert_tokenizer_name)
        self.max_nl_len = max_nl_len
        self.max_sql_len = max_sql_len

        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.samples = []
        all_sql_for_vocab = []

        skey = f"{split_type}-split"

        for entry in data:
            entry_sqls = sorted(entry["sql"], key=lambda x: (len(x), x))
            shortest_sql_template = entry_sqls[0] if entry_sqls else ""


            for s_obj in entry["sentences"]:
                current_split_value = s_obj.get(skey, entry.get(skey))
                if current_split_value != split:
                    continue
                nl_text = s_obj["text"]
                for placeholder, value in s_obj["variables"].items():
                    nl_text = nl_text.replace(placeholder, str(value))

                filled_sql = shortest_sql_template
                for placeholder, value in s_obj["variables"].items():

                    filled_sql = filled_sql.replace(placeholder, str(value))

                self.samples.append({"nl": nl_text, "sql": filled_sql, "all_gold_sqls": entry["sql"], "sentence_vars": s_obj["variables"]})
                if build_sql_vocab: 
                    all_sql_for_vocab.append(filled_sql)

        if build_sql_vocab and sql_vocab is not None:
            print(f"Building SQL vocabulary for {split} split...")
            sql_vocab.build_vocabulary(all_sql_for_vocab)
            print(f"SQL Vocabulary size: {len(sql_vocab)}")
        self.sql_vocab = sql_vocab


    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        nl_text = sample["nl"]
        sql_text = sample["sql"]

        nl_tokenized = self.bert_tokenizer(
            nl_text,
            max_length=self.max_nl_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        nl_input_ids = nl_tokenized.input_ids.squeeze(0)
        nl_attention_mask = nl_tokenized.attention_mask.squeeze(0)

        sql_numericalized = [self.sql_vocab.stoi["<SOS>"]] + \
                             self.sql_vocab.numericalize(sql_text) + \
                             [self.sql_vocab.stoi["<EOS>"]]
        
        sql_input_padded = torch.full((self.max_sql_len,), fill_value=self.sql_vocab.stoi["<PAD>"], dtype=torch.long)

        decoder_input_tokens = sql_numericalized[:-1]
        if len(decoder_input_tokens) > self.max_sql_len:
            decoder_input_tokens = decoder_input_tokens[:self.max_sql_len]
        sql_decoder_input = torch.full((self.max_sql_len,), fill_value=self.sql_vocab.stoi["<PAD>"], dtype=torch.long)
        sql_decoder_input[:len(decoder_input_tokens)] = torch.tensor(decoder_input_tokens, dtype=torch.long)

        target_tokens = sql_numericalized[1:] 
        if len(target_tokens) > self.max_sql_len:
            target_tokens = target_tokens[:self.max_sql_len]
        sql_target = torch.full((self.max_sql_len,), fill_value=self.sql_vocab.stoi["<PAD>"], dtype=torch.long) 
        sql_target[:len(target_tokens)] = torch.tensor(target_tokens, dtype=torch.long)


        return {
            "nl_input_ids": nl_input_ids,
            "nl_attention_mask": nl_attention_mask,
            "sql_decoder_input": sql_decoder_input, 
            "sql_target": sql_target,           
            "nl_text": nl_text,                 
            "sql_text": sql_text,               
            "all_gold_sqls": sample["all_gold_sqls"], 
            "sentence_vars": sample["sentence_vars"] 
        }

def collate_fn(batch):
    nl_input_ids = torch.stack([item["nl_input_ids"] for item in batch])
    nl_attention_mask = torch.stack([item["nl_attention_mask"] for item in batch])
    sql_decoder_input = torch.stack([item["sql_decoder_input"] for item in batch])
    sql_target = torch.stack([item["sql_target"] for item in batch])
    
    nl_texts = [item["nl_text"] for item in batch]
    sql_texts = [item["sql_text"] for item in batch]
    all_gold_sqls_batch = [item["all_gold_sqls"] for item in batch]
    sentence_vars_batch = [item["sentence_vars"] for item in batch]


    return {
        "nl_input_ids": nl_input_ids,
        "nl_attention_mask": nl_attention_mask,
        "sql_decoder_input": sql_decoder_input,
        "sql_target": sql_target,
        "nl_text": nl_texts,
        "sql_text": sql_texts,
        "all_gold_sqls": all_gold_sqls_batch,
        "sentence_vars": sentence_vars_batch
    }

if __name__ == '__main__':
    DATA_PATH = "data/atis.json" 
    BERT_MODEL_NAME = "bert-base-uncased"
    
    print("Initializing SQL Vocabulary...")
    sql_vocab = Vocabulary(freq_threshold=1) 
    
    print("\n--- Loading Training Data & Building Vocab ---")
    train_dataset = ATISBertLSTMSeq2SeqDataset(
        json_path=DATA_PATH,
        split="train",
        split_type="question", 
        bert_tokenizer_name=BERT_MODEL_NAME,
        sql_vocab=sql_vocab,
        build_sql_vocab=True
    )
    print(f"Training samples: {len(train_dataset)}")
    print(f"SQL Vocabulary size: {len(sql_vocab)}")
    print(f"Sample SQL tokenization for '<SOS>': {sql_vocab.stoi['<SOS>']}")
    print(f"Sample SQL tokenization for '<PAD>': {sql_vocab.stoi['<PAD>']}")


    print("\n--- Loading Dev Data ---")
    dev_dataset = ATISBertLSTMSeq2SeqDataset(
        json_path=DATA_PATH,
        split="dev",
        split_type="question",
        bert_tokenizer_name=BERT_MODEL_NAME,
        sql_vocab=sql_vocab, 
        build_sql_vocab=False
    )
    print(f"Dev samples: {len(dev_dataset)}")

    if len(train_dataset) > 0:
        print("\n--- Sample data from Training Set ---")
        sample_idx = 0
        sample_item = train_dataset[sample_idx]
        print(f"NL Text: {sample_item['nl_text']}")
        print(f"NL Input IDs: {sample_item['nl_input_ids'].shape}\n{sample_item['nl_input_ids']}")
        print(f"NL Attention Mask: {sample_item['nl_attention_mask'].shape}\n{sample_item['nl_attention_mask']}")
        
        print(f"Target SQL Text: {sample_item['sql_text']}")
        print(f"SQL Decoder Input (numericalized, for teacher forcing): {sample_item['sql_decoder_input'].shape}\n{sample_item['sql_decoder_input']}")
        print(f"SQL Target (numericalized, for loss): {sample_item['sql_target'].shape}\n{sample_item['sql_target']}")
        
        print("\n--- Decoded SQL (from sql_decoder_input, first 15 tokens) ---")
        decoded_sql_input = [sql_vocab.itos[tok_id.item()] for tok_id in sample_item['sql_decoder_input'][:15] if tok_id.item() != sql_vocab.stoi['<PAD>']]
        print(" ".join(decoded_sql_input))

        print("\n--- Decoded SQL (from sql_target, first 15 tokens) ---")
        decoded_sql_target = [sql_vocab.itos[tok_id.item()] for tok_id in sample_item['sql_target'][:15] if tok_id.item() != sql_vocab.stoi['<PAD>']]
        print(" ".join(decoded_sql_target))

    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)
    
    if len(train_loader) > 0:
        batch = next(iter(train_loader))
        print(f"NL Input IDs : {batch['nl_input_ids'].shape}")
        print(f"SQL : {batch['sql_target'].shape}")
        print(f"NL text : {batch['nl_text'][0]}")
        print(f"First SQL text: {batch['sql_text'][0]}")