import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer
class ClassificationDataset(Dataset):
    def __init__(self, path, split, split_type="question",
                 tokenizer_name="bert-base-uncased", max_len=128):
        assert split in {"train", "dev", "test"}
        self.tok = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_len = max_len
        self.prefix = "Ġ" if "roberta" in tokenizer_name else "##"

        with open(path) as f: data = json.load(f)

        self.template2id, self.tag2id = self._build_dicts(data)
        self.id2tag = {v:k for k,v in self.tag2id.items()}

        skey = f"{split_type}-split"
        self.samples = []
        for entry in data:
            tpl = min(entry["sql"], key=len)
            for s in entry["sentences"]:
                if s.get(skey, entry.get(skey)) != split: continue
                self.samples.append({"text":s["text"],
                                     "vars":s["variables"],
                                     "template":tpl})

    def _build_dicts(self, data):
        tpl2id = {tpl:i for i,tpl in
                  enumerate(sorted({min(e["sql"],key=len) for e in data}))}
        tag_set = {"O"}
        for e in data:
            for s in e["sentences"]:
                tag_set.update(f"{b}-{v}" for v in s["variables"].keys()
                                            for b in ("B","I"))
        tag2id = {t:i for i,t in enumerate(sorted(tag_set))}
        return tpl2id, tag2id

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        ex = self.samples[idx]
        sent = ex["text"]
        for p,v in ex["vars"].items():
            sent = sent.replace(p, v)
        enc = self.tok(sent, add_special_tokens=True,
                       truncation=True, padding="max_length",
                       max_length=self.max_len, return_tensors=None)
        ids  = torch.tensor(enc["input_ids"])
        mask = torch.tensor(enc["attention_mask"])
        toks = self.tok.convert_ids_to_tokens(enc["input_ids"])

        tags = ["O"]*len(toks)
        for p,v in ex["vars"].items():
            vt = self.tok.tokenize(v)
            if not vt: continue
            i=1
            while i<=len(toks)-len(vt)-1:
                if all(toks[i+j].lstrip(self.prefix)==vt[j].lstrip(self.prefix)
                       for j in range(len(vt))):
                    tags[i]   = f"B-{p}"
                    for j in range(1,len(vt)): tags[i+j]=f"I-{p}"
                    i += len(vt)
                else: i+=1
        tag_ids = torch.tensor([self.tag2id[t] for t in tags])
        tpl_id  = torch.tensor(self.template2id[ex["template"]])
        return ids, mask, tag_ids, tpl_id

class Seq2SQLDataset(Dataset):
    def __init__(self, path, split, split_type = "question", tokenizer_name = "t5-base", max_input_len = 512, max_target_len = 512):
        super().__init__()
        assert split in {"train", "dev", "test"}
        assert split_type in {"question", "query"}

        self.tokenizer_name = tokenizer_name
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        skey = f"{split_type}-split"
        self.samples = []
        for entry in data:
            template_sql = min(entry["sql"], key=len)
            for sent in entry["sentences"]:
                this_split = sent.get(skey, entry.get(skey))
                if this_split != split:
                    continue
                self.samples.append({
                    "text": sent["text"],
                    "vars": sent["variables"],    
                    "template": template_sql
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ex = self.samples[idx]

        nl = ex["text"]
        for ph, val in ex["vars"].items():
            nl = nl.replace(ph, val)

        sql = ex["template"]
        for ph, val in ex["vars"].items():
            sql = sql.replace(ph, val)

        enc_in = self.tokenizer(
            nl,
            padding = "max_length",
            truncation = True,
            max_length = self.max_input_len,
            return_tensors = "pt"
        )

        input_ids = enc_in.input_ids.squeeze(0)    
        attention_mask = enc_in.attention_mask.squeeze(0) 

        enc_out = self.tokenizer(
            sql,
            padding = "max_length",
            truncation = True,
            max_length = self.max_target_len,
            return_tensors = "pt"
        )

  
        labels = enc_out.input_ids.squeeze(0)  

        if self.tokenizer_name == "t5-base":
            labels[ labels == self.tokenizer.pad_token_id ] = -100

        return input_ids, attention_mask, labels



