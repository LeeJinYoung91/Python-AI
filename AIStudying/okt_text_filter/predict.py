import os
import torch
import torch.nn as nn
import numpy as np
from konlpy.tag import Okt

# ==========================================
# [1] 모델 불러오기 준비
# ==========================================
# train.py와 같은 폴더에 있는 모델 파일을 찾습니다.
current_dir = os.path.dirname(os.path.abspath(__file__))
load_path = os.path.join(current_dir, 'okt_filter_model.pth')

if not os.path.exists(load_path):
    print(f"❌ 모델 파일이 없어요: {load_path}")
    print("train.py를 먼저 실행해서 파일을 만들어주세요!")
    exit()

print("☕️ Okt 로딩 중...")
okt = Okt()

print("📂 학습된 AI(모델)를 불러오는 중...")
checkpoint = torch.load(load_path)

# 저장된 데이터 꺼내기
loaded_vocab = checkpoint['vocab']
input_size = checkpoint['input_size']
model_state = checkpoint['model_state_dict']

# 모델 뼈대 만들기 (train.py랑 똑같아야 함)
model = nn.Sequential(
    nn.Linear(input_size, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 2)
)
# 기억(가중치) 주입
model.load_state_dict(model_state)
model.eval()  # 시험 모드로 전환
print("✅ 준비 완료! 무엇이든 물어보세요.")


# ------------------------------------------
# [2] 예측 함수 (버그 수정됨!)
# ------------------------------------------
def tokenizer(text):
    return okt.morphs(text, stem=True)


def predict(text):
    # 1. 입력된 글자를 쪼갭니다.
    words = tokenizer(text)

    # 2. 숫자로 바꿉니다.
    vector = np.zeros(input_size)
    found_words = []

    for w in words:
        if w in loaded_vocab:
            idx = loaded_vocab[w]
            vector[idx] = 1
            found_words.append(w)

    # 3. 디버깅용 출력 (어떻게 인식했나 확인)
    print(f"--------------------------------")
    print(f"입력 문장: '{text}'")
    print(f"분석된 단어: {words}")
    print(f"아는 단어 매칭: {found_words}")

    # 4. AI에게 물어봅니다.
    input_tensor = torch.FloatTensor(vector).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)
        # 확률 계산 (Softmax)
        probs = torch.softmax(output, dim=1)
        # 가장 높은 점수 뽑기 (0 아니면 1)
        prediction = torch.argmax(output, 1).item()

    # ★ 여기가 수정된 핵심입니다! ★
    # output[0][0] -> 0번(부정)일 확률
    # output[0][1] -> 1번(긍정)일 확률
    neg_prob = probs[0][0].item() * 100
    pos_prob = probs[0][1].item() * 100

    print(f"📊 AI의 판단: 부정 {neg_prob:.1f}% vs 긍정 {pos_prob:.1f}%")

    return prediction


# ------------------------------------------
# [3] 실행 루프
# ------------------------------------------
while True:
    txt = input("\n문장 입력 (q:종료) > ")
    if txt == 'q': break

    res = predict(txt)

    # 결과 처리 (0: 부정/욕설, 1: 긍정/칭찬)
    if res == 0:
        print("🚨 [차단됨] 부정적인 내용입니다.")
    else:
        print("✅ [전송됨] 긍정적인 내용입니다.")