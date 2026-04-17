import cv2 as cv
import numpy as np
import argparse
import os


def stitch_images(
    img1,
    img2,
    ratio_thresh=0.75,
    ransac_reproj_thresh=5.0,
    debug_prefix=None,
):
    """
    두 장의 이미지를 입력받아 BRISK + BF-Hamming + RANSAC Homography로 스티칭한다.
    img2를 img1 좌표계로 워핑한 뒤 하나의 캔버스로 합친다.
    """
    # 1) 특징점 추출
    detector = cv.BRISK_create()
    keypoints1, descriptors1 = detector.detectAndCompute(img1, None)
    keypoints2, descriptors2 = detector.detectAndCompute(img2, None)

    if descriptors1 is None or descriptors2 is None:
        raise ValueError("특징점 추출 실패: 이미지 겹침(오버랩) 영역이 충분한지 확인하세요.")

    # 2) 특징점 매칭 (KNN + Lowe's Ratio Test)
    matcher = cv.DescriptorMatcher_create("BruteForce-Hamming")
    knn_matches = matcher.knnMatch(descriptors1, descriptors2, k=2)

    good_matches = []
    for pair in knn_matches:
        if len(pair) != 2:
            continue
        m, n = pair
        if m.distance < ratio_thresh * n.distance:
            good_matches.append(m)

    if len(good_matches) < 4:
        raise ValueError("유효 매칭 수가 부족합니다(최소 4개 필요).")

    if debug_prefix:
        pre_debug = cv.drawMatches(
            img1,
            keypoints1,
            img2,
            keypoints2,
            good_matches[:120],
            None,
            flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        cv.imwrite(f"{debug_prefix}_01_ratio_matches.jpg", pre_debug)

    # 3) 대응점 추출
    pts1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches])
    pts2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches])

    # 4) 호모그래피 계산 (img2 -> img1)
    H, inlier_mask = cv.findHomography(pts2, pts1, cv.RANSAC, ransac_reproj_thresh)
    if H is None:
        raise ValueError("호모그래피 계산 실패: 장면이 평면에 가깝고 겹침이 있는지 확인하세요.")

    inlier_mask = inlier_mask.ravel().astype(bool)
    inlier_count = int(np.count_nonzero(inlier_mask))
    inlier_ratio = inlier_count / max(1, len(good_matches))

    if debug_prefix:
        inlier_matches = [m for m, keep in zip(good_matches, inlier_mask) if keep]
        post_debug = cv.drawMatches(
            img1,
            keypoints1,
            img2,
            keypoints2,
            inlier_matches[:120],
            None,
            flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
        )
        cv.imwrite(f"{debug_prefix}_02_inlier_matches.jpg", post_debug)

    print(
        f"[매칭 통계] good={len(good_matches)}, inlier={inlier_count}, inlier_ratio={inlier_ratio:.2f}"
    )

    if inlier_count < 25 or inlier_ratio < 0.10:
        print(
            f"[경고] 호모그래피 신뢰도 낮음: inlier={inlier_count}, ratio={inlier_ratio:.2f}. "
            "매칭 디버그 이미지를 확인하세요."
        )

    # 5) img2를 충분히 큰 캔버스에 워핑 후 img1 복사
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners2 = np.float32([[0, 0], [w2, 0], [w2, h2], [0, h2]]).reshape(-1, 1, 2)
    warped_corners2 = cv.perspectiveTransform(corners2, H).reshape(-1, 2)

    corners1 = np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]])
    all_corners = np.vstack((corners1, warped_corners2))

    x_min, y_min = np.floor(all_corners.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(all_corners.max(axis=0)).astype(int)

    shift_x = -x_min if x_min < 0 else 0
    shift_y = -y_min if y_min < 0 else 0

    T = np.array(
        [
            [1, 0, shift_x],
            [0, 1, shift_y],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )

    out_w = int(x_max - x_min)
    out_h = int(y_max - y_min)

    warped_img2 = cv.warpPerspective(img2, T @ H, (out_w, out_h))

    stitched = warped_img2.copy()

    roi = stitched[shift_y : shift_y + h1, shift_x : shift_x + w1]
    mask_img1 = np.any(img1 > 0, axis=2)
    roi[mask_img1] = img1[mask_img1]

    # 간단한 오버랩 평균 블렌딩 (가산점 아이디어)
    overlap = np.any(roi > 0, axis=2) & np.any(img1 > 0, axis=2)
    if np.any(overlap):
        blended = (
            0.5 * roi[overlap].astype(np.float32) + 0.5 * img1[overlap].astype(np.float32)
        )
        roi[overlap] = blended.astype(np.uint8)

    stitched[shift_y : shift_y + h1, shift_x : shift_x + w1] = roi

    return stitched


def crop_black_borders(image):
    """
    워핑 후 생기는 검은 여백을 자동으로 제거한다.
    가장 큰 외곽 컨투어의 bounding box 기준으로 크롭한다.
    """
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    _, thresh = cv.threshold(gray, 1, 255, cv.THRESH_BINARY)
    contours, _ = cv.findContours(thresh, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    if not contours:
        return image

    largest = max(contours, key=cv.contourArea)
    x, y, w, h = cv.boundingRect(largest)
    return image[y : y + h, x : x + w]


def main(
    show_result=True,
    debug_matches=False,
    ratio_thresh=0.75,
    ransac_reproj_thresh=5.0,
):
    print("이미지를 불러오는 중...")
    img_left = cv.imread("image/left.jpg")
    img_mid = cv.imread("image/middle.jpg")
    img_right = cv.imread("image/right.jpg")

    if img_left is None or img_mid is None or img_right is None:
        raise FileNotFoundError(
            "이미지 로드 실패: image/left.jpg, image/middle.jpg, image/right.jpg 파일을 확인하세요."
        )

    if debug_matches:
        os.makedirs("debug", exist_ok=True)

    print("1/2: Left + Middle 스티칭 중...")
    step1 = stitch_images(
        img_left,
        img_mid,
        ratio_thresh=ratio_thresh,
        ransac_reproj_thresh=ransac_reproj_thresh,
        debug_prefix="debug/step1_left_middle" if debug_matches else None,
    )
    step1 = crop_black_borders(step1)

    print("2/2: (Left+Middle) + Right 스티칭 중...")
    final = stitch_images(
        step1,
        img_right,
        ratio_thresh=ratio_thresh,
        ransac_reproj_thresh=ransac_reproj_thresh,
        debug_prefix="debug/step2_midright_right" if debug_matches else None,
    )
    final = crop_black_borders(final)

    output_path = "my_panorama_result.jpg"
    cv.imwrite(output_path, final)
    print(f"완료: 결과 저장 -> {output_path}")

    if show_result:
        cv.imshow("Final Stitched Image", final)
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BRISK 기반 3장 이미지 파노라마 스티칭")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="결과 창을 띄우지 않고 파일 저장만 수행",
    )
    parser.add_argument(
        "--debug-matches",
        action="store_true",
        help="매칭 디버그 이미지를 debug 폴더에 저장",
    )
    parser.add_argument(
        "--ratio-thresh",
        type=float,
        default=0.75,
        help="Lowe ratio threshold (작을수록 엄격, 기본: 0.75)",
    )
    parser.add_argument(
        "--ransac-thresh",
        type=float,
        default=5.0,
        help="RANSAC reprojection threshold in pixels (기본: 5.0)",
    )
    args = parser.parse_args()

    main(
        show_result=not args.no_show,
        debug_matches=args.debug_matches,
        ratio_thresh=args.ratio_thresh,
        ransac_reproj_thresh=args.ransac_thresh,
    )
