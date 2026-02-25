import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import Counter
import urllib.request  # 인터넷에서 파일 다운로드용

# ==========================================
# [긴급 추가] 맥북 SSL 보안 에러 해결 코드
# ==========================================
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# ---------------------------------------------------------
# [1] 설정 및 데이터 자동 다운로드
# ---------------------------------------------------------
try:
    from kiwipiepy import Kiwi
except ImportError:
    print("❌ 'kiwipiepy'가 없습니다. [ pip install kiwipiepy ] 하세요!")
    exit()

# 현재 폴더 위치 기준
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# ★ 이번엔 파일 이름을 바꿉니다 (욕설 감지 데이터)
file_name = 'curse_data.txt'
file_path = os.path.join(parent_dir, file_name)
save_path = os.path.join(current_dir, 'kiwi_filter_model.pth')

MAX_VOCAB_SIZE = 5000

# ★ 데이터가 없으면 인터넷에서 자동으로 받아옵니다! (GitHub)
if not os.path.exists(file_path):
    print(f"📥 '{file_name}' 다운로드 중... (인터넷 연결 필요)")
    url = "https://raw.githubusercontent.com/2runo/Curse-detection-data/master/dataset.txt"
    urllib.request.urlretrieve(url, file_path)
    print("✅ 다운로드 완료!")

# ---------------------------------------------------------
# [2] Kiwi 준비
# ---------------------------------------------------------
print("🥝 Kiwi 로딩 중...")
kiwi = Kiwi()


def tokenizer(text):
    tokens = kiwi.tokenize(text)
    return [t.form for t in tokens]


# ---------------------------------------------------------
# [3] 데이터 로드 (형식이 조금 다릅니다!)
# ---------------------------------------------------------
def load_data(path):
    raw_data = []
    print("📖 데이터 읽는 중...")
    with open(path, 'r', encoding='utf-8') as f:
        # 이 데이터셋은 헤더가 없거나 다를 수 있어서 바로 읽습니다.
        for line in f:
            line = line.strip()
            if not line: continue

            # ★ 이 데이터는 탭(\t) 대신 파이프(|)로 나뉘어 있습니다.
            # 예: "씨발|1" 또는 "안녕|0"
            parts = line.split('|')

            if len(parts) == 2:
                content = parts[0]
                label = int(parts[1])  # 1: 욕설, 0: 정상
                raw_data.append((content, label))

    return raw_data  # 전체 다 사용


train_data = load_data(file_path)
print(f"🔥 총 {len(train_data)}개의 실전 대화 데이터로 학습합니다.")

# ---------------------------------------------------------
# [4] 단어장 만들기
# ---------------------------------------------------------
print("📊 단어 분석 중...")
all_words = []
for i, (text, label) in enumerate(train_data):
    all_words.extend(tokenizer(text))
    if (i + 1) % 1000 == 0:  # 데이터가 적으니 1000개마다 로그
        print(f" -> {i + 1}개 분석...")

word_counts = Counter(all_words)
most_common_words = word_counts.most_common(MAX_VOCAB_SIZE)

vocab = {word: i for i, (word, count) in enumerate(most_common_words)}
vocab_size = len(vocab)
print(f"📚 단어장 생성 완료! (단어 수: {vocab_size})")


# ---------------------------------------------------------
# [5] 벡터 변환 및 학습 준비
# ---------------------------------------------------------
def text_to_vector(text):
    words = tokenizer(text)
    vector = np.zeros(vocab_size)
    for w in words:
        if w in vocab:
            vector[vocab[w]] = 1
    return vector


print("🔢 벡터 변환 중...")
X_data = [text_to_vector(text) for text, label in train_data]
Y_data = [label for text, label in train_data]

X_train = torch.FloatTensor(np.array(X_data))
Y_train = torch.LongTensor(np.array(Y_data))

# ---------------------------------------------------------
# [6] 모델 학습
# ---------------------------------------------------------
model = nn.Sequential(
    nn.Linear(vocab_size, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 2)
)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("🚀 학습 시작!")
for epoch in range(50):
    optimizer.zero_grad()
    output = model(X_train)
    loss = criterion(output, Y_train)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch + 1}/50] Loss: {loss.item():.4f}")

# ---------------------------------------------------------
# [7] 저장
# ---------------------------------------------------------
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab': vocab,
    'input_size': vocab_size
}, save_path)
print(f"✅ 저장 완료: {save_path}")