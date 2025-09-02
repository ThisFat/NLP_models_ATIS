import json
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from collections import defaultdict, Counter
import spacy
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import random




nlp = spacy.load("en_core_web_sm")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def normalize_space(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def load_data(json_file):
    with open(json_file, 'r') as f:
        data = json.load(f)
    return data

def preprocess_data(data):
    templates = []
    template_id_map = {} 
    template_vars = {} 
    default_values = {} 
    examples = [] 
    all_var_types = set() 

    domain_mappings = {
        'morning': {'departure_time0': '0', 'departure_time1': '1200'},
        'afternoon': {'departure_time0': '1200', 'departure_time1': '1800'},
        'evening': {'departure_time0': '1800', 'departure_time1': '2200'},
        'night': {'departure_time0': '1800', 'departure_time1': '2359'},
        'early morning': {'departure_time0': '0', 'departure_time1': '800'},
        'late evening': {'departure_time0': '2000', 'departure_time1': '2359'},
        'midnight': {'departure_time0': '2330', 'departure_time1': '30'},
        'noon': {'arrival_time0': '1130', 'arrival_time1': '1230'},
        'red eye': {'departure_time0': '2100', 'departure_time1': '2359', 
                  'departure_time2': '0', 'departure_time3': '300', 
                  'arrival_time0': '500', 'arrival_time1': '1200'},
        'nonstop': {'stops0': '0'},
        'direct': {'connections0': '0', 'stops0': '0'},
        'connecting': {'connections0': '1'},
        'one stop': {'stops0': '1'},
        'first class': {'class0': 'FIRST'},
        'business': {'class0': 'BUSINESS'},
        'coach': {'economy0': 'YES'},
        'economy': {'economy0': 'YES'},
        'cheap': {'economy0': 'YES', 'fare_basis_code0': 'Y'},
        'inexpensive': {'economy0': 'YES', 'booking_class0': 'Y'},
        'one way': {'round_trip_required0': 'NO'},
        'round trip': {'round_trip_required0': 'YES'},
        'monday': {'day_name0': 'MONDAY'},
        'tuesday': {'day_name0': 'TUESDAY'},
        'wednesday': {'day_name0': 'WEDNESDAY'},
        'thursday': {'day_name0': 'THURSDAY'},
        'friday': {'day_name0': 'FRIDAY'},
        'saturday': {'day_name0': 'SATURDAY'},
        'sunday': {'day_name0': 'SUNDAY'},
        'weekday': {'day_name0': 'MONDAY', 'day_name1': 'TUESDAY', 
                   'day_name2': 'WEDNESDAY', 'day_name3': 'THURSDAY', 
                   'day_name4': 'FRIDAY'},
        'washington': {'state_code0': 'DC'},
        'around noon': {'arrival_time0': '1130', 'arrival_time1': '1230'},
        'early': {'departure_time0': '0', 'departure_time1': '800'},
        'late': {'departure_time0': '2000', 'departure_time1': '2359'},
        'before noon': {'arrival_time0': '0', 'arrival_time1': '1200'},
        'after noon': {'departure_time0': '1200', 'departure_time1': '2359'},
        'dinnertime': {'arrival_time0': '1700', 'arrival_time1': '2000'},
        'meal': {'meal_code0': 'DINNER'},
        'meals': {'meal_code0': 'DINNER'},
        'breakfast': {'meal_code0': 'BREAKFAST'},
        'dinner': {'meal_code0': 'DINNER'},
        'snack': {'meal_description0': 'SNACK'},
        'washington dc': {'state_code0': 'DC'},
        'baltimore washington': {'state_code0': 'DC'},
        'cheapest': {'economy0': 'YES', 'fare_basis_code0': 'Y'},
        'least expensive': {'economy0': 'YES', 'fare_basis_code0': 'Y'},
        'lowest fare': {'economy0': 'YES', 'fare_basis_code0': 'Y'},
    }
    default_year = '1991'
    for item in data:
        query_split = item['query-split']
        sql_queries = []
        for sql in item['sql']:
            sql = normalize_space(sql)
            sql_queries.append(sql)
        shortest_sql = min(sql_queries, key=len)
        sum_same_sql = 0
        for sql in sql_queries:
            if len(sql) == len(shortest_sql):
                sum_same_sql += 1
        if len(sql_queries) > 1 and sum_same_sql > 1:
            shortest_sql = sorted([q for q in sql_queries if len(q) == len(shortest_sql)])[0]
        if shortest_sql not in template_id_map:
            template_id = len(templates)
            templates.append(shortest_sql)
            template_id_map[shortest_sql] = template_id

            var_pattern = r'"([a-zA-Z0-9_]+)"'
            vars_in_template = re.findall(var_pattern, shortest_sql)
            template_vars[template_id] = vars_in_template
        else:
            template_id = template_id_map[shortest_sql]
        for var in template_vars[template_id]:
            if var not in default_values:
                for var_information in item['variables']:
                    if var_information['name'] == var:
                        default_values[var] = var_information['example']
                        all_var_types.add(var_information['type'])
                        break


        for sentence in item['sentences']:
            question_split = sentence['question-split']
            text = sentence['text']
            variables = sentence['variables']
            true_text = text
            for var_name, var_value in variables.items():
                true_text = true_text.replace(var_name, var_value)

            sql = shortest_sql
            for var_name, var_value in variables.items():
                sql = sql.replace(f'"{var_name}"', f'"{var_value}"')
            variables_to_add = {}

            if 'year0' not in variables:
                variables_to_add['year0'] = default_year 
            true_text_lower = true_text.lower()
            for key_phrase, mappings in domain_mappings.items():
                if key_phrase in true_text_lower:
                    for var_name, var_value in mappings.items():
                        if var_name not in variables:
                            variables_to_add[var_name] = var_value

            for var_name, var_value in variables_to_add.items():
                variables[var_name] = var_value                

            tokens = []
            for token in nlp(true_text):
                tokens.append(token.text)
            tags = ['O'] * len(tokens)

            for var_name, var_value in variables.items():
                var_toekens = []
                for token in nlp(var_value):
                    var_toekens.append(token.text)
                for i in range(len(tokens) - len(var_toekens) + 1):
                    if tokens[i:i + len(var_toekens)] == var_toekens:
                        for j in range(len(var_toekens)):
                            tags[i + j] = 'I-Variable'
            
            tokens, tags = improve_labels(text, variables, nlp)
            all_sql = []
            for sql_template in sql_queries:
                sql_option = sql_template
                for var_name, var_value in variables.items():
                    sql_option = sql_option.replace(f'"{var_name}"', f'"{var_value}"')
                all_sql.append(normalize_space(sql_option))
                        
            examples.append({
                'text': true_text,
                'tokens': tokens,
                'tags': tags,
                'template_id': template_id,
                'sql': sql,
                'all_sql': all_sql,
                'question_split': question_split,
                'query_split': query_split,
                'raw_text': text,
                'variables': variables,
            })
 
    all_tags = set()
    for example in examples:
        all_tags.update(example['tags'])
    
    return {
        'templates': templates,
        'template_vars': template_vars,
        'default_values': default_values,
        'examples': examples,
        'all_tags': sorted(list(all_tags)),
        'all_var_types': sorted(list(all_var_types))
    }

def build_vocab(examples, min_freq=1):
    word_counts = Counter()
    for example in examples:
        for token in example['tokens']:
            word_counts[token.lower()] += 1
    
    vocab = ['<PAD>', '<UNK>']
    for word, count in word_counts.items():
        if count >= min_freq:
            vocab.append(word)
    
    word_to_idx = {word: idx for idx, word in enumerate(vocab)}
    return vocab, word_to_idx

def batch_tokenize(batch, device):
    word_idx_batch = []
    tag_idx_batch = []
    template_id_batch = []
    lengths = []
    examples = []

    max_length = max([item['length'] for item in batch])

    for example_item in batch:
        word_idx = example_item['word_idxs']
        tag_idx = example_item['tag_idxs']
        padding = torch.tensor([0] * (max_length - len(word_idx)), dtype=torch.long)

        word_idx_batch.append(torch.cat([word_idx, padding]))
        tag_idx_batch.append(torch.cat([tag_idx, padding]))
        template_id_batch.append(example_item['template_id'])
        lengths.append(example_item['length'])
        examples.append(example_item['example'])
    
    return{
        'word_idxs': torch.stack(word_idx_batch).to(device),
        'tag_idxs': torch.stack(tag_idx_batch).to(device),
        'template_ids': torch.stack(template_id_batch).to(device),
        'lengths': torch.tensor(lengths).to(device),
        'examples': examples
    }

def improve_labels(text, variables, nlp):
    raw_tokens = [token.text for token in nlp(text)]
    true_text = text
    for var_name, var_value in variables.items():
        true_text = true_text.replace(var_name, var_value)
    
    tokens = [token.text for token in nlp(true_text)]
    tags = ['O'] * len(tokens)

    found_variables = set()
    
    for var_name, var_value in variables.items():
        for match in re.finditer(re.escape(var_value), true_text):
            start_pos = match.start()
            end_pos = match.end()

            start_token_idx = None
            end_token_idx = None
            char_pos = 0
            
            for i, token in enumerate(tokens):
                token_start = char_pos
                token_end = token_start + len(token)

                if token_end > start_pos and token_start < end_pos:
                    if start_token_idx is None:
                        start_token_idx = i
                    end_token_idx = i
                
                char_pos = token_end + 1
            if start_token_idx is not None and end_token_idx is not None:
                for i in range(start_token_idx, end_token_idx + 1):
                    tags[i] = var_name
                found_variables.add(var_name)
    
    for var_name, var_value in variables.items():
        if var_name in found_variables:
            continue
            
        var_tokens = [token.text for token in nlp(var_value)]
        
        for i in range(len(tokens) - len(var_tokens) + 1):
            if tokens[i:i+len(var_tokens)] == var_tokens:
                for j in range(len(var_tokens)):
                    tags[i+j] = var_name
                found_variables.add(var_name)
                break
    for var_name, var_value in variables.items():
        if var_name in found_variables:
            continue
            
        var_tokens = [token.text.lower() for token in nlp(var_value)]
        
        for i in range(len(tokens) - len(var_tokens) + 1):
            if [t.lower() for t in tokens[i:i+len(var_tokens)]] == var_tokens:
                for j in range(len(var_tokens)):
                    tags[i+j] = var_name
                found_variables.add(var_name)
                break

    for var_name in variables.keys():
        if var_name not in found_variables:
            print(f"Warning: Variable {var_name}={variables[var_name]} not found in text '{true_text}'")
    
    return tokens, tags

class ATISDataset(Dataset):
    
    def __init__(self, examples, word_to_idx, tag_to_idx, split_type='question_split', split='train'):
        self.examples = [e for e in examples if e[split_type] == split]
        self.word_to_idx = word_to_idx
        self.tag_to_idx = tag_to_idx
        self.num_templates = max([e['template_id'] for e in examples]) + 1
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        tokens = example['tokens']
        tags = example['tags']
        template_id = example['template_id']
        
        # 将单词转换为索引
        word_idxs = [self.word_to_idx.get(word.lower(), self.word_to_idx['<UNK>']) for word in tokens]
        
        # 将标签转换为索引
        tag_idxs = [self.tag_to_idx.get(tag, self.tag_to_idx['O']) for tag in tags]
        
        return {
            'word_idxs': torch.tensor(word_idxs,dtype=torch.long),
            'tag_idxs': torch.tensor(tag_idxs, dtype=torch.long),
            'template_id': torch.tensor(template_id, dtype=torch.long),
            'length': len(tokens),
            'example': example  
        }

import json
import os

def save_processed_data(data_dict, base_path="data"):
    os.makedirs(base_path, exist_ok=True)
    
    with open(f"{base_path}/templates.json", 'w') as f:
        json.dump(data_dict['templates'], f)

    template_vars_str = {str(k): v for k, v in data_dict['template_vars'].items()}
    with open(f"{base_path}/template_vars.json", 'w') as f:
        json.dump(template_vars_str, f)

    with open(f"{base_path}/default_values.json", 'w') as f:
        json.dump(data_dict['default_values'], f)

    serializable_examples = []
    for example in data_dict['examples']:
        serializable_example = {}
        for key, value in example.items():
            serializable_example[key] = value
        serializable_examples.append(serializable_example)
    
    with open(f"{base_path}/examples.json", 'w') as f:
        json.dump(serializable_examples, f)

    with open(f"{base_path}/all_tags.json", 'w') as f:
        json.dump(data_dict['all_tags'], f)

    if 'all_var_types' in data_dict:
        with open(f"{base_path}/all_var_types.json", 'w') as f:
            json.dump(data_dict['all_var_types'], f)
    
    print(f"Processed data saved to {base_path}/")

def load_processed_data(base_path="data"):
    """Load processed data from JSON files"""

    required_files = ["templates.json", "template_vars.json", "default_values.json", 
                      "examples.json", "all_tags.json"]
    
    for file in required_files:
        if not os.path.exists(f"{base_path}/{file}"):
            return None
    
    data_dict = {}
    
    with open(f"{base_path}/templates.json", 'r') as f:
        data_dict['templates'] = json.load(f)

    with open(f"{base_path}/template_vars.json", 'r') as f:
        template_vars_str = json.load(f)
        data_dict['template_vars'] = {int(k): v for k, v in template_vars_str.items()}

    with open(f"{base_path}/default_values.json", 'r') as f:
        data_dict['default_values'] = json.load(f)

    with open(f"{base_path}/examples.json", 'r') as f:
        data_dict['examples'] = json.load(f)

    with open(f"{base_path}/all_tags.json", 'r') as f:
        data_dict['all_tags'] = json.load(f)

    if os.path.exists(f"{base_path}/all_var_types.json"):
        with open(f"{base_path}/all_var_types.json", 'r') as f:
            data_dict['all_var_types'] = json.load(f)
    
    print(f"Loaded processed data from {base_path}/")
    return data_dict

def save_vocab(vocab, word_to_idx, tag_to_idx, idx_to_tag, base_path="data"):
    """Save vocabulary to JSON files"""
    os.makedirs(base_path, exist_ok=True)

    with open(f"{base_path}/vocab.json", 'w') as f:
        json.dump(vocab, f)

    with open(f"{base_path}/word_to_idx.json", 'w') as f:
        json.dump(word_to_idx, f)

    with open(f"{base_path}/tag_to_idx.json", 'w') as f:
        json.dump(tag_to_idx, f)
    idx_to_tag_str = {str(k): v for k, v in idx_to_tag.items()}
    with open(f"{base_path}/idx_to_tag.json", 'w') as f:
        json.dump(idx_to_tag_str, f)
    
    print(f"Vocabulary saved to {base_path}/")

def load_vocab(base_path="data"):
    """Load vocabulary from JSON files"""
    required_files = ["vocab.json", "word_to_idx.json", "tag_to_idx.json", "idx_to_tag.json"]
    
    for file in required_files:
        if not os.path.exists(f"{base_path}/{file}"):
            return None  
    
    with open(f"{base_path}/vocab.json", 'r') as f:
        vocab = json.load(f)

    with open(f"{base_path}/word_to_idx.json", 'r') as f:
        word_to_idx = json.load(f)

    with open(f"{base_path}/tag_to_idx.json", 'r') as f:
        tag_to_idx = json.load(f)

    with open(f"{base_path}/idx_to_tag.json", 'r') as f:
        idx_to_tag_str = json.load(f)
        idx_to_tag = {int(k): v for k, v in idx_to_tag_str.items()}
    
    print(f"Vocabulary loaded from {base_path}/")
    return vocab, word_to_idx, tag_to_idx, idx_to_tag