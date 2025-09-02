# evaluate.py
import torch, random
from torch.utils.data import DataLoader
from tqdm import tqdm
from cus_dataset import ClassificationDataset
from classificaion_lstm_model  import ClassificationLSTM

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CKPT = 'classifiction_question_lstm_best_model.pth'  
MODEL_NM = 'bert-base-uncased'
HIDDEN = 256
MAX_LEN = 128
BATCH = 32

train_set = ClassificationDataset('data/atis.json', split='train',
                         split_type='question', max_len=MAX_LEN)
TAG2ID = train_set.tag2id          
TEMPLATE2ID = train_set.template2id

test_set = ClassificationDataset('data/atis.json', split='test',
                        split_type='question', max_len=MAX_LEN)
test_loader = DataLoader(test_set, batch_size=BATCH)

model = ClassificationLSTM(MODEL_NM, HIDDEN,
                       num_tags=len(TAG2ID),
                       num_templates=len(TEMPLATE2ID),
                       freeze_model=False).to(DEVICE)
model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
model.eval()

def strict_acc():
    correct, total = 0, 0
    with torch.no_grad():
        for ids, msk, tag_ids, tpl_ids in tqdm(test_loader):
            ids, msk = ids.to(DEVICE), msk.to(DEVICE)
            tag_out, tpl_out = model(ids, msk)

            tpl_ok = (tpl_out.argmax(-1).cpu() == tpl_ids)

            tag_pred = tag_out.argmax(-1).cpu()
            ok = []
            for i in range(len(ids)):
                valid = msk[i].bool().cpu()
                ok.append((tag_pred[i][valid] == tag_ids[i][valid]).all())
            tag_ok = torch.tensor(ok)

            correct += (tpl_ok & tag_ok).sum().item()
            total += len(ids)
    return correct / total

print(f"\nStrict accuracy: {strict_acc():.4%}")


