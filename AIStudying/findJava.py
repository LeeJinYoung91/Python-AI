import os

print("🕵️‍♂️ 자바 엔진(libjli.dylib)을 수색 중입니다... (잠시만 기다려주세요)")

# 맥에서 자바가 설치되는 기본 폴더
search_root = "/Library/Java/JavaVirtualMachines"
found_paths = []

# 폴더를 다 뒤져서 파일 찾기
for root, dirs, files in os.walk(search_root):
    if "libjli.dylib" in files:
        full_path = os.path.join(root, "libjli.dylib")
        found_paths.append(full_path)

print("-" * 50)
if not found_paths:
    print("❌ 충격! 자바 파일이 하나도 검색되지 않았습니다.")
    print("👉 해결책: 자바(JDK)가 제대로 설치되지 않았거나 삭제된 상태입니다.")
else:
    print(f"✅ 총 {len(found_paths)}개의 자바 엔진을 발견했습니다!")
    print("아래 경로 중 하나를 복사해서 코드에 넣어보세요.\n")

    for i, path in enumerate(found_paths):
        print(f"[{i + 1}번 후보]: {path}")

print("-" * 50)