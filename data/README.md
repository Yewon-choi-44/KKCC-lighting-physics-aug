# data

데이터는 커밋하지 않는다. 로컬 경로만 기록한다.

| 데이터 | 용도 | 비고 |
|---|---|---|
| MVTec AD 2 (vial, walnuts, sheet_metal) | 원본·학습·채점 | https://www.mvtec.com/company/research/datasets/mvtec-ad-2 — 라이선스 확인 |
| 공개 다중 조명 데이터 (후보) | 검사 장치 양성 대조 | Multi-Illumination (arXiv 1910.08131), OpenIllumination (arXiv 2309.07921), LL-IAD |

규칙: test_public / test_priv / test_priv_mix 이미지는 생성 조건·합격선·판정선 등 **어떤 결정에도** 쓰지 않는다.
