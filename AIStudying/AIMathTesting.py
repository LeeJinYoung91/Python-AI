import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.datasets as dsets
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

import ssl
ssl._create_default_https_context = ssl._create_unverified_context
# 1. 데이터 준비 (인터넷에서 손글씨 6만 장을 다운로드)
# MNIST 데이터는 28x28 픽셀의 흑백 이미지입니다.
mnist_train = dsets.MNIST(root='MNIST_data/', train=True, transform=transforms.ToTensor(), download=True)
mnist_test = dsets.MNIST(root='MNIST_data/', train=False, transform=transforms.ToTensor(), download=True)

# 데이터 로더 (한 번에 100장씩 묶어서 던져줌 -> 배치 사이즈)
data_loader = torch.utils.data.DataLoader(dataset=mnist_train, batch_size=100, shuffle=True)

# 2. 모델 설계 (여기가 핵심!)
# 이미지 크기: 28 x 28 = 784개의 픽셀 (입력 힌트 개수)
# 최종 정답: 0~9 숫자 (출력 10개)
model = nn.Sequential(
    nn.Linear(784, 256),  # [입력] 784개 픽셀 받아서 -> 256개 특징으로 분석
    nn.ReLU(),  # 꺾기!
    nn.Linear(256, 128),  # [은닉] 256개 받아서 -> 128개로 요약
    nn.ReLU(),  # 또 꺾기!
    nn.Linear(128, 10)  # [출력] 128개 받아서 -> 숫자 0~9에 대한 '확률 10개' 배출!
)

# 3. 학습 설정
criterion = nn.CrossEntropyLoss()  # 분류 문제 전용 채점표 (틀리면 점수 깎음)
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 4. 학습 시작 (5번만 반복)
print("학습 시작! (약 1~2분 소요)")
for epoch in range(5):
    avg_cost = 0
    total_batch = len(data_loader)

    for X, Y in data_loader:
        # 이미지를 한 줄로 쫙 폅니다. (28x28 -> 784)
        # view(-1, 784)는 "100장을 784개짜리 줄로 펴라"는 뜻
        X = X.view(-1, 28 * 28)

        optimizer.zero_grad()  # 초기화
        hypothesis = model(X)  # 예측 (10개의 확률값 나옴)
        cost = criterion(hypothesis, Y)  # 정답(Y)이랑 비교해서 오차 계산
        cost.backward()  # 미분 (기울기 구하기)
        optimizer.step()  # 수정 (학습)

        avg_cost += cost / total_batch

    print(f'[Epoch: {epoch + 1:>4}] cost = {avg_cost:.9f}')

torch.save(model.state_dict(), 'my_mnist_model.pth')
print("모델 저장 완료! (my_mnist_model.pth)")
print("학습 끝!")

# 5. 테스트 (잘 맞추나 볼까요?)
# 테스트 데이터 중 하나를 무작위로 뽑아서 예측
with torch.no_grad():  # 테스트할 때는 학습(미분) 안 함
    X_test = mnist_test.data.view(-1, 28 * 28).float()
    Y_test = mnist_test.targets

    prediction = model(X_test)
    correct_prediction = torch.argmax(prediction, 1) == Y_test
    accuracy = correct_prediction.float().mean()
    print(f'정확도: {accuracy.item() * 100:.2f}%')

    # 눈으로 확인하기 (랜덤 뽑기)
    import random

    r = random.randint(0, len(mnist_test) - 1)
    X_single_data = mnist_test.test_data[r].view(-1, 28 * 28).float()
    Y_single_data = mnist_test.test_labels[r]

    print(f'정답 라벨: {Y_single_data.item()}')
    single_prediction = model(X_single_data)
    print(f'AI 예측: {torch.argmax(single_prediction, 1).item()}')

    # 이미지 보여주기
    plt.imshow(mnist_test.test_data[r].view(28, 28), cmap='Greys', interpolation='nearest')
    plt.show()