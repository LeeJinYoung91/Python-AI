import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.datasets as dsets
import matplotlib.pyplot as plt

# 1. 모델 설계도 (중요: 학습할 때랑 똑같은 구조여야 함!)
# 건담 팔 다리 위치가 바뀌면 안 되니까요.
model = nn.Sequential(
    nn.Linear(784, 256),
    nn.ReLU(),
    nn.Linear(256, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

# 2. 저장된 뇌(가중치) 불러오기
# "빈 깡통 로봇(model)에 학습된 지능(pth)을 주입한다"
model.load_state_dict(torch.load('my_mnist_model.pth'))
model.eval()  # "나 이제 공부 안 하고 시험만 볼 거야" 모드로 전환 (필수)

# 3. 테스트 데이터 가져오기 (다운로드 안 함, 이미 있으니까)
mnist_test = dsets.MNIST(root='MNIST_data/', train=False, transform=transforms.ToTensor(), download=True)

# 4. 실전 테스트 (바로 예측!)
import random
r = random.randint(0, len(mnist_test) - 1)
X_single_data = mnist_test.test_data[r].view(-1, 28 * 28).float()
Y_single_data = mnist_test.test_labels[r]

print(f'정답: {Y_single_data.item()}')
prediction = model(X_single_data)
print(f'AI 예측: {torch.argmax(prediction, 1).item()}')

# 이미지 띄우기
plt.imshow(mnist_test.test_data[r].view(28, 28), cmap='Greys', interpolation='nearest')
plt.show()