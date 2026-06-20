
import json

# train.json 파일 경로
json_path = "C:\\Users\\kimpe\\OneDrive\\바탕 화면\\3-2\\융합시스템최적설계(김성수 교수님)\\발표2\\traffic_light\\train_dataset\\train.json"

# JSON 파일 읽기
with open(json_path, 'r') as f:
    data = json.load(f)

# 이미지 파일과 신호등 색상 정보를 저장할 리스트
image_data = []

# annotations 데이터 파싱
for annotation in data['annotations']:
    filename = annotation['filename']
    # inbox가 비어있지 않은 경우에만 처리
    if annotation['inbox']:
        for light in annotation['inbox']:
            color = light['color']
            image_data.append({'filename': filename, 'color': color})

# 처음 10개 데이터 출력
for item in image_data[:10]:
    print(item)

