import torch
import os

load_path = 'my_filter_model.pth'

if not os.path.exists(load_path):
    print("❌ 파일 없음")
    exit()

checkpoint = torch.load(load_path)
vocab = checkpoint['vocab']
index_to_word = {v: k for k, v in vocab.items()}

print(f"📖 Okt로 학습된 단어장 크기: {len(vocab)}개")
print("="*40)
print("🏆 자주 나온 단어 TOP 20 (기본형으로 보일 겁니다)")
for i in range(20):
    if i in index_to_word:
        print(f"{i}위: {index_to_word[i]}")

print("="*40)
search = input("검색할 단어 (예: 하다, 쓰레기): ")
if search in vocab:
    print(f"✅ '{search}'는 {vocab[search]}번에 있습니다.")
else:
    print(f"❌ '{search}'는 없습니다. (기본형으로 검색해보세요)")