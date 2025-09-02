import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import random
import numpy as np
import math
import time
import re

from bert_lstm_seq2seq_dataset import ATISBertLSTMSeq2SeqDataset, Vocabulary, collate_fn
from bert_lstm_attention_model import BERTEncoder, Attention, DecoderLSTM, Seq2SeqBERTmerksam


SEED = 42
BATCH_SIZE = 16 
BERT_MODEL_NAME = 'bert-base-uncased'
LSTM_ENCODER_HIDDEN_DIM = 256 
LSTM_ENCODER_LAYERS = 1
LSTM_ENCODER_DROPOUT = 0.2
LSTM_ENCODER_BIDIRECTIONAL = True
FREEZE_BERT = True 

SQL_EMB_DIM = 256 
LSTM_DECODER_HIDDEN_DIM = 256 
LSTM_DECODER_LAYERS = 1 
LSTM_DECODER_DROPOUT = 0.2

LEARNING_RATE = 0.001 
N_EPOCHS = 20
CLIP = 1 
TEACHER_FORCING_RATIO_START = 0.7 
TEACHER_FORCING_RATIO_END = 0.3 
EPOCHS_TO_REACH_END_TF = 15 

MAX_NL_LEN = 128  
MAX_SQL_LEN = 512 

DATA_PATH = "data/atis.json" 
# choose the type of model(query or question)
SPLIT_TYPE = "query" 
# choose to train or test, True for training, False for testing
TRANING_CODE = True 

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def epoch_time(start_time, end_time):
    elapsed_time = end_time - start_time
    elapsed_mins = int(elapsed_time / 60)
    elapsed_secs = int(elapsed_time - (elapsed_mins * 60))
    return elapsed_mins, elapsed_secs

def normalize_sql(sql):
    return ' '.join(sql.strip().split()).lower()


print("Initializing SQL Vocabulary...")
sql_vocab = Vocabulary(freq_threshold=1) 

print("Loading training data and building SQL vocabulary...")
train_dataset = ATISBertLSTMSeq2SeqDataset(
    json_path=DATA_PATH, split="train", split_type=SPLIT_TYPE,
    bert_tokenizer_name=BERT_MODEL_NAME, sql_vocab=sql_vocab,
    max_nl_len=MAX_NL_LEN, max_sql_len=MAX_SQL_LEN,
    build_sql_vocab=True 
)
print(f"SQL Vocabulary Size: {len(sql_vocab)}")
SQL_VOCAB_SIZE = len(sql_vocab)
SQL_PAD_IDX = sql_vocab.stoi["<PAD>"]
SQL_SOS_IDX = sql_vocab.stoi["<SOS>"]
SQL_EOS_IDX = sql_vocab.stoi["<EOS>"]


print("Loading development data...")
dev_dataset = ATISBertLSTMSeq2SeqDataset(
    json_path=DATA_PATH, split="dev", split_type=SPLIT_TYPE,
    bert_tokenizer_name=BERT_MODEL_NAME, sql_vocab=sql_vocab, 
    max_nl_len=MAX_NL_LEN, max_sql_len=MAX_SQL_LEN,
    build_sql_vocab=False
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)


encoder_actual_output_dim = LSTM_ENCODER_HIDDEN_DIM * (2 if LSTM_ENCODER_BIDIRECTIONAL else 1)

bert_encoder = BERTEncoder(
    bert_model_name=BERT_MODEL_NAME,
    lstm_hidden_dim=LSTM_ENCODER_HIDDEN_DIM,
    lstm_layers=LSTM_ENCODER_LAYERS,
    lstm_dropout=LSTM_ENCODER_DROPOUT,
    bidirectional_lstm=LSTM_ENCODER_BIDIRECTIONAL,
    freeze_bert=FREEZE_BERT
).to(device)

attention_module = Attention(
    encoder_hidden_dim=encoder_actual_output_dim, 
    decoder_hidden_dim=LSTM_DECODER_HIDDEN_DIM
).to(device)

decoder_lstm = DecoderLSTM(
    output_dim_sql_vocab=SQL_VOCAB_SIZE,
    sql_emb_dim=SQL_EMB_DIM,
    encoder_lstm_hidden_dim=encoder_actual_output_dim, 
    decoder_lstm_hidden_dim=LSTM_DECODER_HIDDEN_DIM,
    decoder_lstm_layers=LSTM_DECODER_LAYERS,
    decoder_lstm_dropout=LSTM_DECODER_DROPOUT,
    attention_module=attention_module
).to(device)

model = Seq2SeqBERTmerksam(bert_encoder, decoder_lstm, device, SQL_PAD_IDX).to(device)
print(f'The model has {count_parameters(model):,} trainable parameters.')

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

criterion = nn.CrossEntropyLoss(ignore_index=SQL_PAD_IDX)


def train_epoch(model, iterator, optimizer, criterion, clip, current_tf_ratio):
    model.train()
    epoch_loss = 0
    
    for i, batch in enumerate(tqdm(iterator, desc="Training")):
        nl_input_ids = batch['nl_input_ids'].to(device)
        nl_attention_mask = batch['nl_attention_mask'].to(device)
        sql_decoder_input = batch['sql_decoder_input'].to(device) 
        sql_target = batch['sql_target'].to(device)    

        optimizer.zero_grad()
        
        outputs, _ = model(nl_input_ids, nl_attention_mask, sql_decoder_input, current_tf_ratio)
        
        
        output_dim = outputs.shape[-1]
        outputs_reshaped = outputs.contiguous().view(-1, output_dim) 
        sql_target_reshaped = sql_target.contiguous().view(-1)      
        
        loss = criterion(outputs_reshaped, sql_target_reshaped)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        epoch_loss += loss.item()
        
    return epoch_loss / len(iterator)

def evaluate_epoch(model, iterator, criterion, sql_vocab_obj, eval_mode="shortest", num_examples=5, output_file=None):
    model.eval()
    epoch_loss = 0
    total_correct = 0
    total_samples = 0
    examples = []

    f_out = None
    if output_file:
        f_out = open(output_file, 'w', encoding='utf-8')
        f_out.write("ID,NL,Predicted_SQL,Gold_SQL,Matched,Matched_Index\n")
    
    all_results = []

    with torch.no_grad():
        for i, batch in enumerate(tqdm(iterator, desc="Evaluating")):
            nl_input_ids = batch['nl_input_ids'].to(device)
            nl_attention_mask = batch['nl_attention_mask'].to(device)
            sql_decoder_input = batch['sql_decoder_input'].to(device) 
            sql_target = batch['sql_target'].to(device) 
            
            outputs, _ = model(nl_input_ids, nl_attention_mask, sql_decoder_input, teacher_forcing_ratio=0.0) 

            output_dim = outputs.shape[-1]
            outputs_reshaped = outputs.contiguous().view(-1, output_dim)
            sql_target_reshaped = sql_target.contiguous().view(-1)
            
            loss = criterion(outputs_reshaped, sql_target_reshaped)
            epoch_loss += loss.item()

            predicted_indices = outputs.argmax(dim=2) 
            
            for j in range(predicted_indices.shape[0]):
                sample_id = i * iterator.batch_size + j
                pred_seq = []
                for token_idx in predicted_indices[j].tolist():
                    if token_idx == SQL_EOS_IDX:
                        break
                    if token_idx != SQL_PAD_IDX and token_idx != SQL_SOS_IDX:
                        pred_seq.append(sql_vocab_obj.itos[token_idx])
                pred_sql_str = normalize_sql(" ".join(pred_seq))

                
                sentence_vars = batch["sentence_vars"][j]
                
                if eval_mode == "shortest":
                    gold_sql_template = sorted(batch["all_gold_sqls"][j], key=lambda x: (len(x), x))[0]
                    true_sql_filled = gold_sql_template
                    for ph, val in sentence_vars.items():
                        true_sql_filled = true_sql_filled.replace(ph, str(val))
                    gold_options = [normalize_sql(true_sql_filled)]
                else: # "any"
                    gold_options = []
                    for sql_template in batch["all_gold_sqls"][j]:
                        filled_g_sql = sql_template
                        for ph, val in sentence_vars.items():
                            filled_g_sql = filled_g_sql.replace(ph, str(val))
                        gold_options.append(normalize_sql(filled_g_sql))
                
                matched = False
                matched_index = -1
                for idx, gold_sql in enumerate(gold_options):
                    if pred_sql_str == gold_sql:
                        matched = True
                        matched_index = idx
                        break
                
                if matched:
                    total_correct += 1
                if len(examples) < num_examples:
                    examples.append({
                        "nl_text": batch["nl_text"][j],
                        "predicted_sql": pred_sql_str,
                        "gold_sql": gold_options[0],  
                        "is_correct": pred_sql_str in gold_options
                    })

                result = {
                    "id": sample_id,
                    "nl_text": batch["nl_text"][j],
                    "predicted_sql": pred_sql_str,
                    "gold_options": gold_options,
                    "matched": matched,
                    "matched_index": matched_index
                }
                all_results.append(result)

                if output_file and f_out:
                    nl_escaped = batch["nl_text"][j].replace('"', '""')
                    pred_escaped = pred_sql_str.replace('"', '""')
                    gold_escaped = gold_options[0].replace('"', '""')
                    matched_gold = ""
                    if matched and matched_index >= 0:
                        matched_gold = gold_options[matched_index].replace('"', '""')
                    
                    f_out.write(f'"{sample_id}","{nl_escaped}","{pred_escaped}","{gold_escaped}","{matched}","{matched_index}"\n')
                    
                    if matched and matched_index > 0:
                        f_out.write(f'"{sample_id}_matched","","","{matched_gold}","",""\n')


                
                
                total_samples += 1
    if output_file and f_out:
        f_out.close()

    print(f"A total of {total_samples} were processed.")
    if total_samples != len(iterator.dataset):
        print(f"total samples is {total_samples} , the dataset is ({len(iterator.dataset)}")
    if output_file:
        analysis_file = output_file.replace('.csv', '_analysis.txt')
        with open(analysis_file, 'w', encoding='utf-8') as f:
            f.write(f"Total sample size: {total_samples}\n")
            f.write(f"Correct sample size: {total_correct}\n")
            f.write(f"accuracy: {total_correct/total_samples*100:.2f}%\n\n")
            
            f.write("Matching pattern analysis:\n")
            match_by_index = [0] * 10 
            for result in all_results:
                if result["matched"] and result["matched_index"] < 10:
                    match_by_index[result["matched_index"]] += 1
            
            for idx, count in enumerate(match_by_index):
                if count > 0:
                    f.write(f"Matching Gold SQL Indexes {idx}: {count} brochure ({count/total_correct*100:.2f}%)\n")

    accuracy = total_correct / total_samples if total_samples > 0 else 0
    return epoch_loss / len(iterator), accuracy, examples




# --- Training Loop ---
best_dev_loss = float('inf')
best_dev_acc = 0.0


tf_decay = (TEACHER_FORCING_RATIO_START - TEACHER_FORCING_RATIO_END) / EPOCHS_TO_REACH_END_TF

if TRANING_CODE:
    print("\n--- Starting Training ---")
    for epoch in range(N_EPOCHS):
        start_time = time.time()

        current_tf_ratio = TEACHER_FORCING_RATIO_START - (epoch * tf_decay)
        current_tf_ratio = max(current_tf_ratio, TEACHER_FORCING_RATIO_END) 

        train_loss = train_epoch(model, train_loader, optimizer, criterion, CLIP, current_tf_ratio)
        output_file = f'data/dev_eval_results_{SPLIT_TYPE}_epoch{epoch+1:02d}.csv'
        dev_loss, dev_accuracy, examples = evaluate_epoch(model, dev_loader, criterion, sql_vocab, eval_mode="shortest",num_examples=5,output_file=output_file) # or "shortest"

        end_time = time.time()
        epoch_mins, epoch_secs = epoch_time(start_time, end_time)

        if dev_loss < best_dev_loss: # Could also use accuracy
            best_dev_loss = dev_loss
            torch.save(model.state_dict(), f'bert_lstm_attention_model_split-{SPLIT_TYPE}.pt')
            print(f"Epoch {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s - Saved Best Model (Loss)")
        elif dev_accuracy > best_dev_acc:
            best_dev_acc = dev_accuracy
            


        print(f'\tEpoch: {epoch+1:02} | Time: {epoch_mins}m {epoch_secs}s')
        print(f'\tTrain Loss: {train_loss:.3f} | Train PPL: {math.exp(train_loss):7.3f}')
        print(f'\t Dev. Loss: {dev_loss:.3f} |  Dev. PPL: {math.exp(dev_loss):7.3f} | Dev. Acc: {dev_accuracy*100:.2f}%')
        print(f'\t Teacher Forcing Ratio: {current_tf_ratio:.3f}')

        print("\n--- Development Set Examples ---")
        for i, example in enumerate(examples):
            print(f"Example {i+1}:")
            print(f"NL: {example['nl_text']}")
            print(f"Predicted SQL: {example['predicted_sql']}")
            print(f"Gold SQL: {example['gold_sql']}")
            print(f"Correct: {'True' if example['is_correct'] else 'False'}")
            print()

    print("\n--- Training Finished ---")
else:
    model.load_state_dict(torch.load(f'bert_lstm_attention_model_split-{SPLIT_TYPE}.pt'))
    test_dataset = ATISBertLSTMSeq2SeqDataset(
        json_path=DATA_PATH, split="test", split_type=SPLIT_TYPE,
        bert_tokenizer_name=BERT_MODEL_NAME, sql_vocab=sql_vocab,
        max_nl_len=MAX_NL_LEN, max_sql_len=MAX_SQL_LEN,
        build_sql_vocab=False
    )
    test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    print(f"Train samples: {len(train_dataset)}")
    print(f"Dev samples: {len(dev_dataset)}")
    print(f"Test samples: {len(test_dataset)}") 

    train_nl = set([sample["nl"] for sample in train_dataset.samples])
    dev_nl = set([sample["nl"] for sample in dev_dataset.samples])
    test_nl = set([sample["nl"] for sample in test_dataset.samples])
    print(f"Overlap between train and dev: {len(train_nl.intersection(dev_nl))}")
    print(f"Overlap between train and test: {len(train_nl.intersection(test_nl))}")
    print(f"Overlap between dev and test: {len(dev_nl.intersection(test_nl))}")
    output_file = f'data/test_eval_results_{SPLIT_TYPE}.csv'
    test_loss, test_accuracy, examples = evaluate_epoch(model, test_dataloader, criterion, sql_vocab, eval_mode="shortest", num_examples=5,output_file=output_file) # or "shortest"
    print(f'Test Loss: {test_loss:.3f} | Test Acc: {test_accuracy*100:.2f}%')
    print("\n--- Test Set Examples ---")
    for i, example in enumerate(examples):
        print(f"Example {i+1}:")
        print(f"NL: {example['nl_text']}")
        print(f"Predicted SQL: {example['predicted_sql']}")
        print(f"Gold SQL: {example['gold_sql']}")
        print(f"Correct: {'True' if example['is_correct'] else 'False'}")
        print()