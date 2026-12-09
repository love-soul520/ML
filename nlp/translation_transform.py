import torch
import pandas as pd
from torch import optim, nn
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from nltk import TreebankWordTokenizer, TreebankWordDetokenizer
from nltk.translate.bleu_score import corpus_bleu
from torch.nn.utils.rnn import pad_sequence
import math


class BaseTokenizer:
    unk_token = '<unk>'  # 类属性
    pad_token = '<pad>'
    start_token = '<sos>'
    end_token = '<eos>'

    @classmethod
    def tokenizer(cls, text) -> list:
        pass

    @classmethod
    def detokenizer(cls, text) -> str:
        pass

    def __init__(self, vocab_list):
        self.vocab_list = vocab_list
        self.vocab_size = len(vocab_list)
        self.word2id = {word: ids for ids, word in enumerate(vocab_list)}
        self.id2word = {ids: word for ids, word in enumerate(vocab_list)}

    def encode(self, text, mark=False):
        tokens = self.tokenizer(text)
        tokens = [self.word2id.get(token, self.word2id['<unk>']) for token in tokens]
        if mark:
            tokens = [self.word2id["<sos>"]] + tokens + [self.word2id["<eos>"]]
        return tokens

    def decode(self, tokens):
        list_text = [self.id2word[token] for token in tokens]
        return self.detokenizer(list_text)


class ChineseTokenizer(BaseTokenizer):
    @classmethod
    def tokenizer(cls, text) -> list[str]:
        return list(text)

    @classmethod
    def detokenizer(cls, tokens) -> str:
        return "".join(tokens)


class EnglishTokenizer(BaseTokenizer):
    @classmethod
    def tokenizer(cls, text) -> list[str]:
        return TreebankWordTokenizer().tokenize(text)

    @classmethod
    def detokenizer(cls, token):
        return TreebankWordDetokenizer().detokenize(token)


def build_vocab(sentences, tokenizer, path):
    vocab_set = set()
    for sentence in sentences:
        vocab_set.update(tokenizer.tokenizer(sentence))
    vocab_list = ['<unk>', '<pad>', '<sos>', '<eos>'] + list(vocab_set)
    with open(path, 'w', encoding='utf-8') as f:
        f.write("\n".join(vocab_list))


def from_vocab(vocab_file_path):
    vocab_list = []
    with open(vocab_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            vocab_list.append(line.strip())
        return vocab_list


def preprocess():
    df = pd.read_csv('E:/BaiduWangpanDownload/cmn.txt', sep='\t', names=["en", 'cn'], usecols=[0, 1],
                     encoding="utf-8").dropna()
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)
    path_cn = "./data/transform_trans_cn.txt"
    path_en = "./data/transform_trans_en.txt"
    build_vocab(train_df['cn'], ChineseTokenizer, path_cn)
    build_vocab(train_df['en'], EnglishTokenizer, path_en)
    vocab_cn = from_vocab("./data/transform_trans_cn.txt")
    vocab_en = from_vocab("./data/transform_trans_en.txt")
    cn_tokenizer = ChineseTokenizer(vocab_cn)
    en_tokenizer = EnglishTokenizer(vocab_en)
    train_df['cn'] = train_df['cn'].apply(lambda text: cn_tokenizer.encode(text))
    test_df['cn'] = test_df['cn'].apply(lambda text: cn_tokenizer.encode(text))
    train_df['en'] = train_df['en'].apply(lambda text: en_tokenizer.encode(text, mark=True))
    test_df['en'] = test_df['en'].apply(lambda text: en_tokenizer.encode(text, mark=True))
    train_df.to_json("./data/transform_trans_train.jsonl", orient="records", lines=True)
    test_df.to_json("./data/transform_trans_test.jsonl", orient="records", lines=True)


class TranslationDataset(Dataset):
    def __init__(self, path):
        super().__init__()
        self.dataset = pd.read_json(path, orient="records", lines=True).to_dict(orient="records")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        inputs = torch.tensor(self.dataset[item]['cn'])
        outputs = torch.tensor(self.dataset[item]['en'])
        return inputs, outputs


def collate_fn(batch):
    inputs, outputs = zip(*batch)
    inputs = pad_sequence(inputs, batch_first=True, padding_value=1)
    outputs = pad_sequence(outputs, batch_first=True, padding_value=1)
    return inputs, outputs


def get_dataloader(train=True):
    path = './data/transform_trans_' + ('train.jsonl' if train else 'test.jsonl')
    dataset = TranslationDataset(path)
    return DataLoader(dataset, batch_size=64, shuffle=True, collate_fn=collate_fn)


class PositionEncoding(nn.Module):
    def __init__(self, seq_len, d_model):
        super().__init__()
        position_matrix = torch.zeros(size=(seq_len, d_model), dtype=torch.float)
        for i in range(len(position_matrix)):
            for j in range(0, len(position_matrix[0]), 2):
                position_matrix[i, j] = math.sin(i / (10000 ** (j / d_model)))
                position_matrix[i, j + 1] = math.cos(i / (10000 ** (j / d_model)))
        self.register_buffer("position_matrix", position_matrix)

    '''普通 Tensor 不允许同一维度的长度不一致'''

    def forward(self, embed):
        seq_len = embed.shape[1]
        return embed + self.position_matrix[:seq_len]


class TranslationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cn_embedding = nn.Embedding(2749, embedding_dim=128, padding_idx=1)
        self.en_embedding = nn.Embedding(7412, embedding_dim=128, padding_idx=1)
        self.position_encoding = PositionEncoding(128, 128)
        self.transformer = nn.Transformer(d_model=128, nhead=4, num_decoder_layers=2, num_encoder_layers=2,
                                          batch_first=True)
        self.linear = nn.Linear(in_features=128, out_features=7412)

    def forward(self, inputs, tgt, src_padding_mask, tgt_mask):
        memory = self.encode(inputs, src_padding_mask)
        outputs = self.decode(memory, tgt, tgt_mask, src_padding_mask)
        return self.linear(outputs)

    def encode(self, inputs, src_key_padding_mask):
        embed = self.cn_embedding(inputs)
        position = self.position_encoding(embed)
        memory = self.transformer.encoder(position, src_key_padding_mask=src_key_padding_mask)
        return memory

    def decode(self, memory, inputs, tgt_mask, memory_key_padding_mask):
        embed = self.en_embedding(inputs)
        position = self.position_encoding(embed)
        '''为什么编码器没有使用参数tgt_key_padding_mask'''
        outputs = self.transformer.decoder(position, memory, tgt_mask=tgt_mask,
                                           memory_key_padding_mask=memory_key_padding_mask)
        return outputs


def train():
    min_loss = float('inf')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TranslationModel().to(device)
    dataset_train = get_dataloader(train=True)
    loss = nn.CrossEntropyLoss(ignore_index=1)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for epoch in range(20):
        total_loss = 0
        for inputs, targets in dataset_train:
            inputs = inputs.to(device=device)
            targets = targets.to(device=device)
            decoder_inputs = targets[:, :-1]
            decoder_targets = targets[:, 1:]
            src_padding_mask = (inputs == 1)
            seq_len = decoder_targets.shape[1]
            tgt_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1).to(device)
            outputs = model(inputs, decoder_inputs, src_padding_mask, tgt_mask)
            loss_value = loss(outputs.transpose(1, 2), decoder_targets)
            loss_value.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss_value.item()
        print(f"损失：{total_loss / len(dataset_train)}")
        if total_loss < min_loss:
            min_loss = total_loss
            torch.save(model.state_dict(), './models/translation_transform_model.pt')


def predict():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cn_tokenizer = from_vocab("./data/transform_trans_cn.txt")
    en_tokenizer = from_vocab("./data/transform_trans_en.txt")
    model = TranslationModel().to(device)
    model.load_state_dict(torch.load('./models/translation_transform_model.pt'))
    print('欢迎使用中英翻译模型!输入q或者quit退出...')
    while True:
        '''假如是一批已经被<pad>填充好的数据'''
        user_input = input("> ")
        generated_ids = []
        cn_tokens = ChineseTokenizer(cn_tokenizer)
        en_token = EnglishTokenizer(en_tokenizer)
        cn_ids = cn_tokens.encode(user_input)
        inputs = torch.tensor([cn_ids]).to(device)
        memory = model.encode(inputs, inputs == 1)
        decoder_input = torch.full(size=(inputs.shape[0], 1), fill_value=2).to(device)
        is_finished = torch.full(size=(inputs.shape[0],), fill_value=False).to(device)
        for i in range(128):
            tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_input.shape[1]).to(device)
            outputs = model.decode(memory, decoder_input, tgt_mask, inputs == 1)
            outputs = model.linear(outputs)
            next_token_ids = torch.argmax(outputs, dim=-1)
            next_token_ids = next_token_ids[:, -1:]
            generated_ids.append(next_token_ids)
            is_finished |= (next_token_ids.squeeze(1) == 3)
            decoder_input = torch.cat([decoder_input, next_token_ids], dim=-1)
            if is_finished.all():
                break
        generated_tensor = torch.cat(generated_ids, dim=1)
        generated_list = generated_tensor.tolist()
        for i, sentence_ids in enumerate(generated_list):
            if 3 in sentence_ids:
                index = sentence_ids.index(3)
                generated_list[i] = sentence_ids[:index]
        for i in generated_list:
            print(en_token.decode(i))


def evaluate():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TranslationModel().to(device)
    model.load_state_dict(torch.load('./models/translation_transform_model.pt'))
    dataset_train = get_dataloader(train=False)

    model.eval()
    generated_tensor = []
    references = []
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(dataset_train):
            print(f"评估进度：{batch_idx + 1}/{len(dataset_train)}")
            generated_ids = []
            inputs = inputs.to(device=device)
            targets = targets.to(device=device)
            memory = model.encode(inputs, inputs == 1)
            decoder_input = torch.full(size=(inputs.shape[0], 1), fill_value=2).to(device)
            is_finished = torch.full(size=(inputs.shape[0],), fill_value=False).to(device)
            for i in range(128):
                print(f"生成{i}个词")
                tgt_mask = model.transformer.generate_square_subsequent_mask(decoder_input.shape[1]).to(device)
                outputs = model.decode(memory, decoder_input, tgt_mask, inputs == 1)
                outputs = model.linear(outputs[:, -1, :])
                next_token_ids = torch.argmax(outputs, dim=-1, keepdim=True)
                generated_ids.append(next_token_ids)
                is_finished |= (next_token_ids.squeeze(1) == 3)
                decoder_input = torch.cat([decoder_input, next_token_ids], dim=-1)
                if is_finished.all():
                    break
            references.extend([[target[1:target.index(3)]] for target in targets.tolist()])
            generated_tensor.extend(torch.cat(generated_ids, dim=1).tolist())
        for i, sentence_ids in enumerate(generated_tensor):
            if 3 in sentence_ids:
                eos_pos = sentence_ids.index(3)
                generated_tensor[i] = sentence_ids[:eos_pos]
        print(corpus_bleu(references, generated_tensor))
        return corpus_bleu(references, generated_tensor)


if __name__ == '__main__':
    predict()
