# Homework #5 Image Stitching

## 1. 과제 목표
주어진 3장의 이미지를 자동으로 정합하여 하나의 큰 파노라마 이미지를 생성한다.

## 2. 구현 요약
본 프로젝트는 OpenCV의 고수준 스티처 API를 직접 호출하지 않고, 특징점 기반 정합 파이프라인을 직접 구현했다.

구현 파일:
- image_stitching.py

입력 이미지:
- image/left.jpg
- image/middle.jpg
- image/right.jpg

출력 이미지:
- my_panorama_result.jpg

## 3. 필수 기능 반영 내용 (15점)
### 3-1. 3장 이상의 이미지 셋 사용
- left, middle, right 총 3장의 이미지를 사용한다.
- 이미지 간 겹침 영역(overlap)이 존재하도록 촬영된 셋을 사용한다.

### 3-2. 직접 구현한 자동 정합
다음 단계를 코드로 직접 구현했다.
1. BRISK 특징점 추출
2. BF-Hamming KNN 매칭
3. Lowe Ratio Test로 오매칭 제거
4. RANSAC Homography 계산
5. Perspective Warping 및 캔버스 병합
6. 2단계 스티칭
   - 1단계: Left + Middle
   - 2단계: (1단계 결과) + Right

### 3-3. 고수준 API 미사용
- cv.Stitcher_create 또는 cv2.Stitcher_create 같은 고수준 스티칭 API를 사용하지 않았다.

## 4. 추가 기능 반영 내용 (5점)
다음 커스텀 기능을 추가했다.

1. 블랙 보더 자동 제거
- 워핑 후 생기는 검은 여백을 컨투어 기반으로 자동 크롭한다.

2. 오버랩 구간 블렌딩
- 겹치는 영역을 평균 블렌딩하여 경계 이음새를 완화한다.

3. 매칭 디버그 시각화
- Ratio Test 통과 매칭과 RANSAC 인라이어 매칭을 이미지로 저장한다.
- 저장 경로:
  - debug/step1_left_middle_01_ratio_matches.jpg
  - debug/step1_left_middle_02_inlier_matches.jpg
  - debug/step2_midright_right_01_ratio_matches.jpg
  - debug/step2_midright_right_02_inlier_matches.jpg

4. 파라미터 튜닝 옵션
- ratio threshold와 ransac threshold를 실행 옵션으로 조절 가능하다.

## 5. 실행 방법
### 5-1. 필요 라이브러리
- Python 3.x
- opencv-python
- numpy

### 5-2. 실행 명령
기본 실행(결과 창 표시):

    python image_stitching.py

창 없이 결과 저장만 실행:

    python image_stitching.py --no-show

매칭 디버그 이미지까지 저장:

    python image_stitching.py --no-show --debug-matches

튜닝 파라미터 사용 예시:

    python image_stitching.py --no-show --debug-matches --ratio-thresh 0.72 --ransac-thresh 4.0

## 6. 결과 이미지
최종 파노라마:

![Final Panorama](my_panorama_result.jpg)

매칭 디버그 예시:

![Step1 Ratio Matches](debug/step1_left_middle_01_ratio_matches.jpg)
![Step1 Inlier Matches](debug/step1_left_middle_02_inlier_matches.jpg)

## 7. 저장소 업로드 체크리스트
과제 안내 조건에 맞춰 아래 항목을 확인한다.

- 저장소 이름을 과제용으로 명확히 작성
- 저장소 Description 작성
- README에 프로그램 설명과 기능 설명 포함
- 결과 스크린샷 또는 동영상 첨부

권장 Description 예시:
- Image stitching homework using BRISK, KNN matching, Lowe ratio test, and RANSAC homography in OpenCV.

## 8. 파일 구조
- image_stitching.py
- image/left.jpg
- image/middle.jpg
- image/right.jpg
- my_panorama_result.jpg
- debug/*.jpg
