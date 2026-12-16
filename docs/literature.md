# 선행 연구 요약 (2026-12-16)

전체 정리본: Claude Doc "선행 연구 조사: 생성형 조명 증강의 물리 검증과 이상 탐지" (https://claude.ai/artifact/LVozDAAGXVNV4dbJs6CLfS)

> 체계적 문헌 고찰이 아니다. "찾지 못했다" ≠ "없다".

## 결론
(1) relighting으로 **정상** 이미지를 생성해 이상 탐지 **학습**에 쓰고, (2) **물리 검사**로 선별하고, (3) 물리적 정확성과 **가성불량 감소**의 관계를 본 연구는 찾지 못했다. 부품은 각각 존재한다.

## 가장 가까운 연구
| 연구 | 관계 |
|---|---|
| Nikolov, *Augmenting Anomaly Detection Datasets with Relighting and Depth Estimation* (AIS 2025) | IC-Light로 AD 데이터 relighting. **평가 전용**, 물리 검사 없음, 학습 적용은 향후 과제 |
| Küchler 외, *Do Image Editing Models Understand Lighting?* (arXiv 2606.26738, 2026) | 비율 사진(SIE)·저주파 기울기(LFE)로 조명 편집 채점. 검사 ①의 구현 참고. AD 무관 |
| Kang 외 (arXiv 2512.23227, 2025) | 생성 **불량** 이미지를 LightGlue 매칭 개수로 필터링. 구조 검사 (b)의 저비용 대안 |

## 분야별
- 조명 강건 AD: MVTec AD 2 (arXiv 2503.21622), VAND 3.0 보고서 (arXiv 2509.17615), Hoang 외 JCDE 2025 (실제 밝음/어둠 쌍, LL-IAD)
- 생성 증강 AD: Capogrosso 외 (2406.00501), Girella 외 (2407.03961) — 대부분 불량 생성, 품질 확인은 사람. Yoo 외 TMLR 2023 (2208.07734) — 증강 선택이 성공의 착시를 만듦
- Relighting 증강: IC-Light (ICLR 2025), Chogovadze 외 (2110.13996)
- 생성 이미지 물리 일관성: Farid (2207.13744), Sarkar 외 CVPR 2024 (2311.17138), UniLumos (2511.01678)
- 기초 물리: 내재 영상(Barrow & Tenenbaum 1978), Debevec 외 SIGGRAPH 2000(빛의 중첩), Blinn 1977(반각 벡터), Shafer 1985(이색성 반사), Woodham 1980(측광 스테레오)
- 평가 원칙: Hendrycks & Dietterich ICLR 2019(ImageNet-C), Geirhos 외 2020(지름길 학습), Gulrajani & Lopez-Paz ICLR 2021(도메인 일반화 모델 선택), Kapoor & Narayanan 2023(누출)

## 남은 조사
- VAND 3.0 Category 1 상위 해법의 증강 방식
- Google Scholar / Semantic Scholar 키워드 전수 검색
- 양성 대조 후보 데이터셋 접근 조건, 투명 물체 포함 여부
