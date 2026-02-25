import os
import torch
import torch.nn as nn
import numpy as np
from kiwipiepy import Kiwi

# ---------------------------------------------------------
# [1] 모델 불러오기
# ---------------------------------------------------------
# 현재 폴더에서 모델 파일을 찾습니다.
current_dir = os.path.dirname(os.path.abspath(__file__))
load_path = os.path.join(current_dir, 'kiwi_filter_model.pth')

if not os.path.exists(load_path):
    print(f"❌ 모델 파일이 없습니다: {load_path}")
    print("먼저 train.py를 실행해서 학습을 완료해주세요!")
    exit()

print("🥝 Kiwi 로딩 중...")
kiwi = Kiwi()

print("📂 학습된 AI 모델을 불러오는 중...")
checkpoint = torch.load(load_path)

# 저장된 정보 꺼내기
loaded_vocab = checkpoint['vocab']
input_size = checkpoint['input_size']
model_state = checkpoint['model_state_dict']

# 모델 뼈대 다시 만들기 (학습할 때랑 똑같아야 함)
model = nn.Sequential(
    nn.Linear(input_size, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 2)
)
# 기억(가중치) 주입
model.load_state_dict(model_state)
model.eval()  # 시험 모드로 설정 (필수!)
print("✅ 준비 완료! 욕설 필터링 시스템이 가동됩니다.")


# ---------------------------------------------------------
# [2] 예측 함수 (핵심 로직)
# ---------------------------------------------------------
def tokenizer(text):
    tokens = kiwi.tokenize(text)
    return [t.form for t in tokens]


def predict(text):
    # 1. 입력된 글자를 쪼갭니다.
    words = tokenizer(text)

    # 2. 숫자로 변환 (학습된 단어장 사용)
    vector = np.zeros(input_size)
    found_words = []

    for w in words:
        if w in loaded_vocab:
            idx = loaded_vocab[w]
            vector[idx] = 1
            found_words.append(w)  # AI가 알아들은 단어 기록

    # 3. 디버깅용 출력 (어떻게 판단했는지 보여줌)
    print(f"--------------------------------")
    print(f"입력: '{text}'")
    print(f"분석: {words}")
    print(f"인식된 단어: {found_words}")

    # 4. AI에게 물어보기
    input_tensor = torch.FloatTensor(vector).unsqueeze(0)

    with torch.no_grad():
        output = model(input_tensor)
        # 확률 계산 (Softmax)
        probs = torch.softmax(output, dim=1)
        # 가장 높은 점수 뽑기 (0 아니면 1)
        prediction = torch.argmax(output, 1).item()

    # ★ [중요 수정] 확률 해석 올바르게 고침 ★
    # probs[0][0] = 0번(부정)일 확률
    # probs[0][1] = 1번(긍정)일 확률
    normal_prob = probs[0][0].item() * 100
    abuse_prob = probs[0][1].item() * 100

    print(f"📊 분석: 정상({normal_prob:.1f}%) vs 욕설({abuse_prob:.1f}%)")

    return prediction


# ... (실행 루프) ...
while True:
    txt = input("\n문장 입력 (종료: q) > ")
    if txt == 'q': break

    res = predict(txt)

    # 1이 욕설입니다!
    if res == 1:
        print("🚨 [차단됨] 욕설이 감지되었습니다!")
    else:
        print("✅ [전송됨] 예쁜 말이네요.")