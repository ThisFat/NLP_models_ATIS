import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import random
import numpy as np
from tqdm import tqdm
import re
import os

from processor_data import (load_data, preprocess_data, build_vocab, batch_tokenize, normalize_space, ATISDataset, load_processed_data, save_processed_data, load_vocab, save_vocab)
from template_prediction import (TemplatePredictionModel, train_template_prediction_model, evaluate_template_prediction_model)
from label_prediction import (LabelPredictionModel, train_label_prediction_model, evaluate_label_prediction_model, extract_labels_from_tags)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def evaluate_language2sql(template_model, 
                          tagger_model, 
                          dataloader, 
                          templates, 
                          template_vars, 
                          default_values, 
                          tag_to_idx, 
                          idx_to_tag, 
                          device):
    template_model.eval()
    tagger_model.eval()
    correct = 0
    total = 0
    predictions = []
    golds = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            word_idxs = batch['word_idxs']
            lengths = batch['lengths']
            examples = batch['examples']

            # Template prediction
            template_logits = template_model(word_idxs, lengths)
            _, template_predictions = torch.max(template_logits, dim=1)

            # Label prediction
            tag_logits = tagger_model(word_idxs)
            _, tag_predictions = torch.max(tag_logits, dim=2)

            # Convert predictions to SQL queries
            for i in range(len(examples)):
                example = examples[i]
                prediction_temp_id = template_predictions[i].item()
                prediction_tags = []
                for j in range(lengths[i]):
                    prediction_tags.append(tag_predictions[i,j].item())
                var_values = extract_labels_from_tags(example['tokens'], prediction_tags, idx_to_tag)

                for var in template_vars[prediction_temp_id]:
                    if var not in var_values:
                        var_values[var] = default_values.get(var,'')
                
                prediction_sql = templates[prediction_temp_id]
                for var, value in var_values.items():

                    prediction_sql = prediction_sql.replace(f'"{var}"', f'"{value}"')
                
                #gold_sql = normalize_space(example['sql'])
                prediction_sql = normalize_space(prediction_sql)
                is_correct = False
                gold_sql = ''

                if 'all_sql' in example:
                    for gold_sql_i in example['all_sql']:
                        if prediction_sql == normalize_space(gold_sql_i):
                            gold_sql = normalize_space(gold_sql_i)
                            is_correct = True
                            break
                else:
                    gold_sql = normalize_space(example['sql'])
                    is_correct = (prediction_sql == gold_sql)

                if is_correct:
                    correct += 1
                total += 1
                predictions.append(prediction_sql)
                golds.append(gold_sql)
    accuracy = correct / total if total > 0 else 0.0
    print(f"Accuracy: {accuracy:.4f}")
    return accuracy, predictions, golds

def prediction2sql(text, 
                   template_model, 
                   tagger_model, 
                   templates, 
                   template_vars, 
                   default_values,
                   word_to_idx, tag_to_idx, 
                   idx_to_tag, 
                   device, 
                   nlp):
    tokens = [token.text for token in nlp(text)]

    #word_idxs = torch.tensor([word_to_idx.get(token.lower(), word_to_idx['<UNK>']) for token in tokens], dtype=torch.long).unsqueeze(0).to(device)
    word_idxs = [word_to_idx.get(word.lower(), word_to_idx['<UNK>']) for word in tokens]
    word_idxs_tensor = torch.tensor([word_idxs]).to(device)
    lengths = torch.tensor([len(tokens)]).to(device)

    template_model.eval()
    with torch.no_grad():
        template_logits = template_model(word_idxs_tensor, lengths)
        _, template_predictions = torch.max(template_logits, dim=1)
        pred_temp_id = template_predictions.item()

    tagger_model.eval()
    with torch.no_grad():
        tag_logits = tagger_model(word_idxs_tensor)
        _, tag_predictions = torch.max(tag_logits, dim=2)
        pred_tag = [tag_predictions[0, j].item() for j in range(len(tokens))]

    var_values = extract_labels_from_tags(tokens, pred_tag, idx_to_tag)
    for var in template_vars[pred_temp_id]:
        if var not in var_values:
            var_values[var] = default_values.get(var, '')

    pred_sql = templates[pred_temp_id]
    for var, value in var_values.items():

        pred_sql = pred_sql.replace(f'"{var}"', f'"{value}"')
    
    return normalize_space(pred_sql)

def write_predictions_to_file(predictions, golds, split_name):
    os.makedirs("results", exist_ok=True)
    with open(f"results/{split_name}_predictions.txt", 'w') as f:
        for i, (pred, gold) in enumerate(zip(predictions, golds)):
            f.write(f"Example {i+1}:\n")
            f.write(f"Prediction: {pred}\n")
            f.write(f"Gold: {gold}\n")
            f.write(f"Correct: {pred == gold}\n\n")



def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processed_data = load_processed_data()

    if processed_data is None:
        print("Processing data from scratch...")
        print("Loading data...")
        data = load_data("data/atis.json")
        print("Preprocessing data...")
        processed_data = preprocess_data(data)
        save_processed_data(processed_data)
    templates = processed_data['templates']
    template_vars = processed_data['template_vars']
    default_values = processed_data['default_values']
    examples = processed_data['examples']
    all_tags = processed_data['all_tags']

    print(f"all tags are: {all_tags}")

    vocab_data = load_vocab()

    if vocab_data is None:
        print("Building vocabulary...")
        vocab, word_to_idx = build_vocab(examples)
        tag_to_idx = {tag: idx for idx, tag in enumerate(all_tags)}
        idx_to_tag = {idx: tag for tag, idx in tag_to_idx.items()}
        # Save vocabulary for future runs
        save_vocab(vocab, word_to_idx, tag_to_idx, idx_to_tag)
    else:
        vocab, word_to_idx, tag_to_idx, idx_to_tag = vocab_data
    
    print(f"Vocabulary size: {len(vocab)}")
    print(f"Number of tags: {len(tag_to_idx)}")

    print("Creating dataset...")
    train_dataset_q = ATISDataset(examples, word_to_idx, tag_to_idx, split_type="question_split", split="train")
    dev_dataset_q = ATISDataset(examples, word_to_idx, tag_to_idx, split_type="question_split", split="dev")
    test_dataset_q = ATISDataset(examples, word_to_idx, tag_to_idx, split_type="question_split", split="test")

    def collate_fn(batch):
        return batch_tokenize(batch, device)
    
    batch_size = 32
    train_dataloader_q = DataLoader(train_dataset_q, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    dev_dataloader_q = DataLoader(dev_dataset_q, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_dataloader_q = DataLoader(test_dataset_q, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    vocab_size = len(vocab)
    embed_dim = 128
    hidden_dim = 256
    num_templates = len(templates)
    num_tags = len(tag_to_idx)
    print(f"Number of templates: {num_templates}, Number of tags: {num_tags}")
   
    print("\n===== Question Split =====")
    lr = 0.001
    weight_decay = 1e-5
    drop_rate = 0.4
    template_model_q = TemplatePredictionModel(vocab_size, embed_dim, hidden_dim, num_templates,dropout_rate=drop_rate).to(device)
    tagger_model_q = LabelPredictionModel(vocab_size, embed_dim, hidden_dim, num_tags, dropout_rate=drop_rate).to(device)

    template_optimizer_q = optim.AdamW(template_model_q.parameters(), lr=lr, weight_decay=weight_decay)
    tagger_optimizer_q = optim.AdamW(tagger_model_q.parameters(), lr=lr, weight_decay=weight_decay)
    template_criterion_q = nn.CrossEntropyLoss()
    tagger_criterion_q = nn.CrossEntropyLoss()

    template_scheduler = optim.lr_scheduler.ReduceLROnPlateau(template_optimizer_q, mode='min', factor=0.5, patience=2)
    tagger_scheduler = optim.lr_scheduler.ReduceLROnPlateau(tagger_optimizer_q, mode='min', factor=0.5, patience=2)


    print("Training Template Prediction Model...")
    train_template_prediction_model(
        template_model_q, 
        train_dataloader_q, 
        template_optimizer_q, 
        template_criterion_q, 
        device, 
        num_epochs=10, 
        val_loader=dev_dataloader_q,
        scheduler=template_scheduler,
        patience=5)
    print("Training Label Prediction Model...")
    train_label_prediction_model(
        tagger_model_q, 
        train_dataloader_q, 
        tagger_optimizer_q, 
        tagger_criterion_q ,
        device, 
        num_epochs=10,
        val_loader=dev_dataloader_q,
        scheduler=tagger_scheduler,
        patience=5)

    print("Evaluating Template Prediction Model...")
    dev_accuracy_q, dev_predictions_q, dev_golds_q = evaluate_language2sql(template_model_q, tagger_model_q, dev_dataloader_q, templates, template_vars, default_values, tag_to_idx, idx_to_tag, device)

    print("Evaluating Test Prediction Model...")
    test_accuracy_q, test_predictions_q, test_golds_q = evaluate_language2sql(template_model_q, tagger_model_q, test_dataloader_q, templates, template_vars, default_values, tag_to_idx, idx_to_tag, device)

    os.makedirs("models", exist_ok=True)
    torch.save(template_model_q.state_dict(), "models/template_model_q.pth")
    torch.save(tagger_model_q.state_dict(), "models/tagger_model_q.pth")

    
    print("\n===== Query Split =====")

    train_dataset_q2 = ATISDataset(examples, word_to_idx, tag_to_idx, split_type="query_split", split="train")
    dev_dataset_q2 = ATISDataset(examples, word_to_idx, tag_to_idx, split_type="query_split", split="dev")
    test_dataset_q2 = ATISDataset(examples, word_to_idx, tag_to_idx, split_type="query_split", split="test")

    train_dataloader_q2 = DataLoader(train_dataset_q2, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    dev_dataloader_q2 = DataLoader(dev_dataset_q2, batch_size=batch_size,shuffle=False, collate_fn=collate_fn)
    test_dataloader_q2 = DataLoader(test_dataset_q2, batch_size=batch_size,shuffle=False, collate_fn=collate_fn)

    template_model_q2 = TemplatePredictionModel(vocab_size, embed_dim, hidden_dim, num_templates,dropout_rate=drop_rate).to(device)
    tagger_model_q2 = LabelPredictionModel(vocab_size, embed_dim, hidden_dim, num_tags,dropout_rate=drop_rate).to(device)

    template_optimizer_q2 = optim.AdamW(template_model_q2.parameters(), lr=lr, weight_decay=weight_decay)
    tagger_optimizer_q2 = optim.AdamW(tagger_model_q2.parameters(), lr=lr, weight_decay=weight_decay)
    template_scheduler_q2 = optim.lr_scheduler.ReduceLROnPlateau(
        template_optimizer_q2, mode='min', factor=0.5, patience=2
    )
    tagger_scheduler_q2 = optim.lr_scheduler.ReduceLROnPlateau(
        tagger_optimizer_q2, mode='min', factor=0.5, patience=2
    )

    print("Training Template Prediction Model...")
    train_template_prediction_model(
        template_model_q2, 
        train_dataloader_q2, 
        template_optimizer_q2, 
        template_criterion_q, 
        device, 
        num_epochs=10, 
        val_loader=dev_dataloader_q2,
        scheduler=template_scheduler_q2,
        patience=5)
    print("Training Label Prediction Model...")
    train_label_prediction_model(
        tagger_model_q2, 
        train_dataloader_q2, 
        tagger_optimizer_q2, 
        tagger_criterion_q ,
        device, num_epochs=10, 
        val_loader=dev_dataloader_q2,
        scheduler=tagger_scheduler_q2,
        patience=5)

    print("Evaluating Template Prediction Model...")
    dev_accuracy_q2, dev_predictions_q2, dev_golds_q2 = evaluate_language2sql(template_model_q2, tagger_model_q2, dev_dataloader_q2, templates, template_vars, default_values, tag_to_idx, idx_to_tag, device)
    print("Evaluating Test Prediction Model...")
    test_accuracy_q2, test_predictions_q2, test_golds_q2 = evaluate_language2sql(template_model_q2, tagger_model_q2, test_dataloader_q2, templates, template_vars, default_values, tag_to_idx, idx_to_tag, device)
    
    torch.save(template_model_q2.state_dict(), "models/template_model_q2.pth")
    torch.save(tagger_model_q2.state_dict(), "models/tagger_model_q2.pth")

    print("\n===== Example of a forecast =====")
    print("===============================================")
    print(f"Question Split - Development set accuracy: {dev_accuracy_q:.4f}, Test Set Accuracy: {test_accuracy_q:.4f}")
    print(f"Question Split - dev-predictions: {dev_predictions_q[:1]} - test-predictions: {test_predictions_q[:1]}")
    print(f"Question Split - dev-golds: {dev_golds_q[:1]} - test-golds: {test_golds_q[:1]}")
    print("===============================================")
    print(f"Query Split - Development set accuracy: {dev_accuracy_q2:.4f}, Test Set Accuracy: {test_accuracy_q2:.4f}")
    print(f"Query Split - dev-predictions: {dev_predictions_q2[:1]} - test-predictions: {test_predictions_q2[:1]}")
    print(f"Query Split - dev-golds: {dev_golds_q2[:1]} - test-golds: {test_golds_q2[:1]}")
    write_predictions_to_file(test_predictions_q, test_golds_q, "question_split_test")
    write_predictions_to_file(test_predictions_q2, test_golds_q2, "query_split_test")
    print("\n===== Sample Forecast =====")
    import spacy
    nlp = spacy.load("en_core_web_sm")
    
    example_text = "show me flights from dallas to boston"
    print(f"importation: {example_text}")
    pred_sql = prediction2sql(
        example_text, template_model_q, tagger_model_q, 
        templates, template_vars, default_values, 
        word_to_idx, tag_to_idx, idx_to_tag, device, nlp
    )
    print(f"Predictive SQL: {pred_sql}")

if __name__ == "__main__":
    main()
