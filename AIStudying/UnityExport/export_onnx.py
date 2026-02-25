import torch  # 딥러닝의 핵심 라이브러리 (AI의 뇌를 만드는 도구)
import torch.nn as nn  # 뉴럴 네트워크의 층(Layer)을 만드는 도구
import torch.optim as optim  # 학습을 시키는 선생님(최적화) 도구
import numpy as np  # 숫자 계산을 위한 라이브러리
import json  # 단어장(Vocab)을 파일로 저장할 때 쓰는 포맷
import os  # 파일 경로를 찾거나 만들 때 씀
import urllib.request  # 인터넷에서 파일을 다운로드할 때 씀

# =================================================================
# [1] 데이터 다운로드 및 설정
# =================================================================

# 현재 파일 위치를 기준으로 경로를 잡습니다. (어디서 실행해도 에러 안 나게)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

# 다운로드 받을 파일 이름과 저장할 위치 설정
file_path = os.path.join(parent_dir, 'curse_data.txt')  # 학습 데이터
save_onnx_path = os.path.join(current_dir, 'BadWordFilter.onnx')  # 유니티용 모델
save_json_path = os.path.join(current_dir, 'vocab.json')  # 유니티용 단어장

# 맥북에서 SSL 보안 에러가 날 때, "보안 검사 무시해"라고 설정하는 코드
import ssl

ssl._create_default_https_context = ssl._create_unverified_context

# 파일이 없으면 깃허브에서 다운로드 (2runo님의 욕설 데이터)
if not os.path.exists(file_path):
    print("📥 데이터 다운로드 중...")
    url = "https://raw.githubusercontent.com/2runo/Curse-detection-data/master/dataset.txt"
    urllib.request.urlretrieve(url, file_path)


# =================================================================
# [2] 글자 단위(Character-level) 전처리
# =================================================================
# 유니티에는 Kiwi(형태소 분석기)가 없으므로, 그냥 '글자' 하나하나를 쪼갭니다.
# 예: "바보 멍청이" -> ['바', '보', ' ', '멍', '청', '이']
def tokenizer(text):
    return list(text)


# 파일에서 데이터를 읽어오는 함수
def load_data(path):
    raw_data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            # 데이터가 "욕설문장|1" 처럼 파이프(|)로 나뉘어 있음
            parts = line.strip().split('|')
            if len(parts) == 2:
                # (문장, 라벨) 형태로 저장
                raw_data.append((parts[0], int(parts[1])))
    return raw_data


# 데이터 로드 실행
train_data = load_data(file_path)
print(f"🔥 학습 데이터: {len(train_data)}개 로딩 완료")

# --- 단어장(사전) 만들기 ---
all_chars = []
for text, label in train_data:
    all_chars.extend(tokenizer(text))  # 모든 글자를 다 모음

# 중복 제거(set) 하고 가나다순 정렬(sorted)
unique_chars = sorted(list(set(all_chars)))

# 글자에 번호를 매김. (예: '가':1, '나':2 ...)
# 0번은 [UNK] (모르는 글자)를 위해 비워둡니다. 그래서 i+1부터 시작
vocab = {char: i + 1 for i, char in enumerate(unique_chars)}
vocab_size = len(vocab) + 1  # 0번 포함해서 전체 크기 계산

print(f"📚 글자 사전 크기: {vocab_size}개 (한글/특수문자 포함)")


# =================================================================
# [3] 모델 학습 (Training)
# =================================================================

# 문장을 숫자 벡터(0과 1)로 바꾸는 함수
def text_to_vector(text):
    vector = np.zeros(vocab_size)  # 0으로 채워진 빈 종이
    for char in text:
        if char in vocab:
            # 해당 글자가 있으면 그 번호 칸을 1로 체크
            vector[vocab[char]] = 1
    return vector


# 전체 데이터를 숫자로 변환
X_data = [text_to_vector(text) for text, label in train_data]
Y_data = [label for text, label in train_data]

# 파이토치가 이해하는 텐서(Tensor) 형태로 변환
X_train = torch.FloatTensor(np.array(X_data))
Y_train = torch.LongTensor(np.array(Y_data))

# 모델 설계 (뇌 구조)
model = nn.Sequential(
    nn.Linear(vocab_size, 128),  # 입력층: 글자 개수만큼 받아서 128개 특징 추출
    nn.ReLU(),  # 활성화 함수
    nn.Linear(128, 64),  # 은닉층: 128개를 64개로 압축
    nn.ReLU(),  # 활성화 함수
    nn.Linear(64, 2)  # 출력층: 최종 2개 (0:정상, 1:욕설) 확률 출력
)

# 학습 설정
criterion = nn.CrossEntropyLoss()  # 채점 기준
optimizer = optim.Adam(model.parameters(), lr=0.001)  # 선생님

print("🚀 학습 시작...")
for epoch in range(50):  # 50번 공부
    optimizer.zero_grad()
    output = model(X_train)
    loss = criterion(output, Y_train)  # 오차 계산
    loss.backward()
    optimizer.step()  # 가중치 수정

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}/50 Loss: {loss.item():.4f}")

# =================================================================
# [4] 유니티용 파일 내보내기 (Export) - ★ 여기가 핵심 ★
# =================================================================
print("📦 유니티용 파일 변환 중...")

# 1. 단어장(Vocab)을 JSON 파일로 저장
# 유니티(C#)는 파이썬 딕셔너리를 못 읽습니다. 그래서 JSON이라는 공통 언어로 저장해줍니다.
with open(save_json_path, 'w', encoding='utf-8') as f:
    json.dump(vocab, f, ensure_ascii=False)

# 2. 모델을 ONNX 파일로 저장
model.eval()  # 평가 모드로 전환

# 더미 데이터(가짜 입력) 생성
# ONNX로 변환하려면 "데이터가 이렇게 흘러간다"라고 한번 시범을 보여줘야 합니다.
# 그래서 모양만 같은 가짜 데이터를 하나 만듭니다.
dummy_input = torch.zeros(1, vocab_size)

torch.onnx.export(model,  # 1. 변환할 모델
                  dummy_input,  # 2. 시범용 가짜 데이터
                  save_onnx_path,  # 3. 저장할 파일 이름 (.onnx)
                  export_params=True,  # 4. 학습된 가중치도 같이 저장할래? (당연히 True)
                  opset_version=19,  # 5. ONNX 버전 (9~11이 유니티랑 호환성이 좋음)
                  do_constant_folding=True,  # 6. 상수 최적화 (속도 빨라짐)
                  input_names=['input'],  # 7. 입력 데이터 이름표 (유니티에서 찾을 때 씀)
                  output_names=['output'],  # 8. 출력 데이터 이름표
                  # 9. 가변 길이 설정 (중요!)
                  # 입력 문장이 1개일 수도, 100개일 수도 있으니 'batch_size'는 고정이 아니라고 알려줌
                  dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}})

print(f"✅ 변환 완료!")
print(f"1. {save_onnx_path} (모델 파일 -> 유니티 Assets 폴더로)")
print(f"2. {save_json_path} (단어장 파일 -> 유니티 Assets 폴더로)")