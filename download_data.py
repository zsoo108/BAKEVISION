
import os
from getpass import getpass
from roboflow import Roboflow

# API 키는 코드에 직접 작성하지 않기
api_key = os.getenv("ROBOFLOW_API_KEY")

if not api_key:
    api_key = getpass("Roboflow API Key:")

# Roboflow API 연결
rf = Roboflow(api_key=api_key)

# 데이터셋 프로젝트 선택
project = rf.workspace("breads-rlrso").project("bread-1azfu")

# 실제 접근 가능한 버전 확인
print(project.get_version_information())

# 위에서 확인한 버전을 지정
version_number = 4

dataset = project.version(version_number).download(
    "yolov8",
    location="./data/bread"
)

print("데이터 다운로드 경로:", dataset.location)