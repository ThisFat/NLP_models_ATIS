import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
import random

class BERTEncoder(nn.Module):
    def __init__(self, bert_model_name="bert-base-uncased", lstm_hidden_dim=256, lstm_layers=1, lstm_dropout=0.1, bidirectional_lstm=False, freeze_bert=True):
        super().__init__()
        self.bert = AutoModel.from_pretrained(bert_model_name)
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        bert_output_dim = self.bert.config.hidden_size
        self.lstm_hidden_dim = lstm_hidden_dim
        self.bidirectional_lstm = bidirectional_lstm

        self.lstm = nn.LSTM(
            input_size=bert_output_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_layers,
            batch_first=True, 
            dropout=lstm_dropout if lstm_layers > 1 else 0,
            bidirectional=bidirectional_lstm
        )
        
        if bidirectional_lstm:
            self.fc_hidden = nn.Linear(lstm_hidden_dim * 2, lstm_hidden_dim)
            self.fc_cell = nn.Linear(lstm_hidden_dim * 2, lstm_hidden_dim)


    def forward(self, nl_input_ids, nl_attention_mask):
        with torch.set_grad_enabled(not self.bert.training): 
             bert_outputs = self.bert(input_ids=nl_input_ids, attention_mask=nl_attention_mask)
        
        embedded_sequence = bert_outputs.last_hidden_state 
        
        encoder_outputs, (hidden, cell) = self.lstm(embedded_sequence)

        if self.bidirectional_lstm:

            hidden = hidden.view(self.lstm.num_layers, 2, -1, self.lstm_hidden_dim)
            cell = cell.view(self.lstm.num_layers, 2, -1, self.lstm_hidden_dim)
            
            last_layer_hidden_fwd = hidden[-1, 0, :, :] 
            last_layer_hidden_bwd = hidden[-1, 1, :, :] 
            combined_hidden = torch.cat((last_layer_hidden_fwd, last_layer_hidden_bwd), dim=1)
            
            last_layer_cell_fwd = cell[-1, 0, :, :]
            last_layer_cell_bwd = cell[-1, 1, :, :]
            combined_cell = torch.cat((last_layer_cell_fwd, last_layer_cell_bwd), dim=1)

            hidden = torch.tanh(self.fc_hidden(combined_hidden)).unsqueeze(0) 
            cell = torch.tanh(self.fc_cell(combined_cell)).unsqueeze(0) 
        else:
            pass 

        return encoder_outputs, hidden, cell


class Attention(nn.Module):
    def __init__(self, encoder_hidden_dim, decoder_hidden_dim):
        super().__init__()

        self.attn_W_encoder = nn.Linear(encoder_hidden_dim, decoder_hidden_dim, bias=False)
        self.attn_W_decoder = nn.Linear(decoder_hidden_dim, decoder_hidden_dim, bias=False)
        self.attn_v = nn.Linear(decoder_hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs, src_mask=None):
        
        batch_size = encoder_outputs.shape[0]
        src_len = encoder_outputs.shape[1]

        
        proj_encoder_outputs = self.attn_W_encoder(encoder_outputs)
        proj_decoder_hidden = self.attn_W_decoder(decoder_hidden.unsqueeze(1))

        energy = torch.tanh(proj_encoder_outputs + proj_decoder_hidden)
        
        attention_scores = self.attn_v(energy).squeeze(2)

        if src_mask is not None:
            attention_scores = attention_scores.masked_fill(src_mask == 0, -1e10) 
        
        alpha = F.softmax(attention_scores, dim=1)
        
        context_vector = torch.bmm(alpha.unsqueeze(1), encoder_outputs)
        
        return context_vector.squeeze(1), alpha.squeeze(1)


class DecoderLSTM(nn.Module):
    def __init__(self, output_dim_sql_vocab, sql_emb_dim, encoder_lstm_hidden_dim, decoder_lstm_hidden_dim,
                 decoder_lstm_layers=1, decoder_lstm_dropout=0.1, attention_module=None):
        super().__init__()
        self.output_dim_sql_vocab = output_dim_sql_vocab
        self.sql_embedding = nn.Embedding(output_dim_sql_vocab, sql_emb_dim)
        
        
        self.lstm = nn.LSTM(
            input_size=sql_emb_dim + encoder_lstm_hidden_dim, 
            hidden_size=decoder_lstm_hidden_dim,
            num_layers=decoder_lstm_layers,
            batch_first=True, 
            dropout=decoder_lstm_dropout if decoder_lstm_layers > 1 else 0
        )
        self.attention = attention_module
        
        
        self.fc_out = nn.Linear(decoder_lstm_hidden_dim, output_dim_sql_vocab)
        self.dropout = nn.Dropout(decoder_lstm_dropout)

    def forward(self, sql_token_input, decoder_hidden, decoder_cell, encoder_outputs, nl_src_mask):
        sql_token_input = sql_token_input.unsqueeze(1) 
        
        embedded_sql = self.dropout(self.sql_embedding(sql_token_input))

        context_vector, alpha = self.attention(decoder_hidden[-1], encoder_outputs, nl_src_mask)
        
        rnn_input = torch.cat((embedded_sql, context_vector.unsqueeze(1)), dim=2)
        
        output, (new_decoder_hidden, new_decoder_cell) = self.lstm(rnn_input, (decoder_hidden, decoder_cell))
        prediction = self.fc_out(output.squeeze(1))
        
        return prediction, new_decoder_hidden, new_decoder_cell, alpha


class Seq2SeqBERTmerksam(nn.Module):
    def __init__(self, encoder, decoder, device, sql_pad_idx):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        self.sql_pad_idx = sql_pad_idx

    def forward(self, nl_input_ids, nl_attention_mask, sql_decoder_input, teacher_forcing_ratio=0.5):

        batch_size = sql_decoder_input.shape[0]
        sql_seq_len = sql_decoder_input.shape[1] 
        sql_vocab_size = self.decoder.output_dim_sql_vocab

        outputs = torch.zeros(batch_size, sql_seq_len, sql_vocab_size).to(self.device)
        attentions = torch.zeros(batch_size, sql_seq_len, nl_input_ids.shape[1]).to(self.device) 

        encoder_lstm_outputs, encoder_hidden, encoder_cell = self.encoder(nl_input_ids, nl_attention_mask)

        decoder_hidden = encoder_hidden
        decoder_cell = encoder_cell
        
        current_sql_token = sql_decoder_input[:, 0] 

        for t in range(sql_seq_len):
            prediction, decoder_hidden, decoder_cell, alpha = self.decoder(
                current_sql_token, decoder_hidden, decoder_cell, encoder_lstm_outputs, nl_attention_mask
            )

            outputs[:, t, :] = prediction
            if alpha is not None: 
                 attentions[:, t, :] = alpha

            teacher_force = random.random() < teacher_forcing_ratio
            
            top1_predicted_token = prediction.argmax(1) 
            
            if t < sql_seq_len -1: 
                 next_ground_truth_token = sql_decoder_input[:, t+1]
            else: 
                 next_ground_truth_token = torch.full_like(top1_predicted_token, self.sql_pad_idx)


            current_sql_token = next_ground_truth_token if teacher_force else top1_predicted_token
            

        return outputs, attentions