import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import Counter
from konlpy.tag import Okt

# ==========================================
# [1] 경로 및 기본 설정 (여기가 제일 중요!)
# ==========================================
# 현재 이 파일(train.py)이 있는 폴더의 위치를 알아냅니다.
# 예: /Users/jinyounglee/.../okt_text_filter
current_dir = os.path.dirname(os.path.abspath(__file__))

# 내 폴더의 '부모(상위) 폴더'를 찾습니다. (..과 같습니다)
# 예: /Users/jinyounglee/.../AIStudying
parent_dir = os.path.dirname(current_dir)

# 1. 학습 데이터는 부모 폴더에 있습니다.
file_path = os.path.join(parent_dir, 'ratings_train.txt')

# 2. 모델은 현재 폴더(okt_text_filter)에 저장합니다. (관리하기 편하게)
save_path = os.path.join(current_dir, 'okt_filter_model.pth')

MAX_VOCAB_SIZE = 20000  # 단어장 크기 (2만 개 단어만 외우겠다)

print(f"📂 데이터 읽는 위치: {file_path}")
print(f"💾 모델 저장 위치: {save_path}")

# ------------------------------------------
# [2] 형태소 분석기(Okt) 준비
# ------------------------------------------
print("☕️ 자바(Okt) 분석기를 로딩 중입니다...")
try:
    # 이미 .zshrc에 설정을 했다면 괄호 안은 비워도 됩니다.
    okt = Okt()
    print("✅ Okt 로딩 성공!")
except Exception as e:
    print(f"❌ Okt 에러 발생: {e}")
    exit()


def tokenizer(text):
    # 문장을 단어로 쪼개고, 기본형으로 바꿉니다.
    # 예: "먹었다" -> ['먹다']
    return okt.morphs(text, stem=True)


# ------------------------------------------
# [3] 데이터 로드 (파일 읽기)
# ------------------------------------------
def load_data(path):
    raw_data = []
    if not os.path.exists(path):
        print(f"❌ 파일을 못 찾겠어요: {path}")
        return []

    print("📖 책(데이터)을 펼쳐서 읽는 중...")
    with open(path, 'r', encoding='utf-8') as f:
        next(f)  # 첫 줄(제목 줄)은 건너뜀
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) == 3:
                # (문장, 정답) 형태로 담기
                # 정답: 0은 부정(욕설), 1은 긍정
                raw_data.append((parts[1], int(parts[2])))

    return raw_data[:80000]  # 8만 개만 공부합니다.


train_data = load_data(file_path)
print(f"🔥 총 {len(train_data)}개 문장으로 공부를 시작합니다.")

# ------------------------------------------
# [4] 단어장 만들기 (Vocab)
# ------------------------------------------
print("📊 문장들을 단어로 쪼개서 분석 중...")
all_words = []

# 모든 문장을 단어로 쪼개서 리스트에 담습니다.
for i, (text, label) in enumerate(train_data):
    words = tokenizer(text)
    all_words.extend(words)
    if (i + 1) % 10000 == 0:
        print(f" -> {i + 1} 문장 분석 완료...")

# 가장 많이 나온 단어 10000개만 추려서 단어장을 만듭니다.
word_counts = Counter(all_words)
most_common_words = word_counts.most_common(MAX_VOCAB_SIZE)

# 단어에 번호를 붙입니다. {'바보': 0, '사랑': 1 ...}
vocab = {word: i for i, (word, count) in enumerate(most_common_words)}
vocab_size = len(vocab)
print(f"📚 단어장 완성! (AI가 아는 단어 수: {vocab_size}개)")


# ------------------------------------------
# [5] 데이터를 숫자로 변환 (Vectorization)
# ------------------------------------------
def text_to_vector(text):
    words = tokenizer(text)
    vector = np.zeros(vocab_size)  # 0으로 채워진 빈 종이
    for w in words:
        if w in vocab:
            index = vocab[w]
            vector[index] = 1  # 단어장에 있는 단어면 1로 체크
    return vector


print("🔢 문장을 컴퓨터가 이해하는 숫자(0과 1)로 바꾸는 중...")
X_data = [text_to_vector(text) for text, label in train_data]
Y_data = [label for text, label in train_data]

# 파이토치용 데이터로 변환
X_train = torch.FloatTensor(np.array(X_data))
Y_train = torch.LongTensor(np.array(Y_data))

# ------------------------------------------
# [6] AI 모델 설계 및 학습
# ------------------------------------------
# 뇌 구조 만들기
model = nn.Sequential(
    nn.Linear(vocab_size, 64),  # 입력층
    nn.ReLU(),
    nn.Linear(64, 32),  # 은닉층
    nn.ReLU(),
    nn.Linear(32, 2)  # 출력층 (0:부정, 1:긍정)
)

optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

print("🚀 AI 학습 시작! (Loss가 줄어드는지 보세요)")
for epoch in range(200):  # 50번 반복 학습
    optimizer.zero_grad()
    output = model(X_train)
    loss = criterion(output, Y_train)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"학습 진행률 [{epoch + 1}/50] 오차값(Loss): {loss.item():.4f}")

# ------------------------------------------
# [7] 저장하기
# ------------------------------------------
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab': vocab,
    'input_size': vocab_size
}, save_path)

print(f"✅ 저장 완료! 파일 위치: {save_path}")
print("이제 predict.py를 실행하세요.")