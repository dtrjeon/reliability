# 신뢰성 분석 (Streamlit)
차량 판매량 + RO(수리) 정보 → 네바다 차트 → 2-모수 와이블(구간자료 MLE, 순위회귀 참고).

## 실행
```
pip install -r requirements.txt
streamlit run streamlit_app.py
```
## 배포 (Streamlit Community Cloud)
share.streamlit.io → New app → 저장소 `dtrjeon/reliability`, Branch `main`, Main file `streamlit_app.py`.

## 파일
- `streamlit_app.py` UI / `reliability_core.py` 계산 / `index_reliability.html` 기존 HTML 버전
