from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN
from pptx.dml.color import RGBColor
import os

# --- File Paths ---
desktop_path = os.path.join(os.path.expanduser("~"), "Desktop")
plots_dir = os.path.join(desktop_path, "presentation_plots")
plot1_path = os.path.join(plots_dir, "rf_pca_comparison.png")
plot2_path = os.path.join(plots_dir, "boosting_r2_comparison.png")
plot3_path = os.path.join(plots_dir, "boosting_mae_comparison.png")
output_pptx_path = os.path.join(desktop_path, "인빅프_발표자료.pptx")

# --- Presentation Content ---
prs = Presentation()

# --- Slide 1: Title ---
slide_layout = prs.slide_layouts[0]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
subtitle = slide.placeholders[1]
title.text = "PCA가 회귀 모델 성능에 미치는 영향 분석"
subtitle.text = "보스턴 주택 가격 예측 데이터셋을 중심으로\n\n인공지능 빅데이터 프로젝트"

# --- Slide 2: Introduction ---
slide_layout = prs.slide_layouts[1]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
content = slide.placeholders[1]
title.text = "1. 서론: 연구 배경 및 목적"
content.text_frame.text = "연구 배경"
p = content.text_frame.add_paragraph()
p.text = "머신러닝 모델의 성능 향상을 위해 다양한 피처 엔지니어링 기법이 사용됨. 특히, 특성(feature)이 많은 데이터의 경우 차원 축소 기법인 주성분 분석(PCA)이 널리 사용됨."
p.level = 1

p = content.text_frame.add_paragraph()
p.text = "PCA는 정보 손실을 최소화하며 데이터의 차원을 줄이는 효과적인 방법이지만, 이로 인한 정보 손실이 모델 성능에 항상 긍정적인 영향을 미치는 것은 아님."
p.level = 1

content.text_frame.add_paragraph().text = "연구 목적"
p = content.text_frame.add_paragraph()
p.text = "보스턴 주택 가격 예측 데이터에 PCA를 적용했을 때와 아닐 때의 회귀 모델 성능을 비교 분석."
p.level = 1
p = content.text_frame.add_paragraph()
p.text = "이를 통해 PCA가 특정 데이터셋과 모델 조합에서 성능 향상에 기여하는지, 혹은 오히려 성능을 저하시키는지 실증적으로 규명하고자 함."
p.level = 1


# --- Slide 3: Dataset & EDA ---
slide_layout = prs.slide_layouts[1]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
content = slide.placeholders[1]
title.text = "2. 데이터셋 및 탐색적 데이터 분석(EDA)"
content.text_frame.text = "데이터셋: 보스턴 주택 가격 (Boston Housing)"
p = content.text_frame.add_paragraph()
p.text = "13개의 수치형 특성(예: 범죄율, 방 개수)과 1개의 타겟 변수(주택 가격 중앙값)로 구성."
p.level = 1

content.text_frame.add_paragraph().text = "EDA: 특성 간 상관관계 분석"
p = content.text_frame.add_paragraph()
p.text = "상관관계 히트맵 분석 결과, 일부 특성들 간에 높은 상관관계(다중공선성)가 발견됨."
p.level = 1
p = content.text_frame.add_paragraph()
p.text = "예: RAD(고속도로 접근성)와 TAX(재산세율)의 상관계수 = 0.91"
p.level = 2
p = content.text_frame.add_paragraph()
p.text = "이러한 다중공선성은 모델의 불안정성을 야기할 수 있어, PCA와 같은 차원 축소 기법의 적용을 고려하게 되는 주요한 동기가 됨."
p.level = 1


# --- Slide 4: Methodology ---
slide_layout = prs.slide_layouts[1]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
content = slide.placeholders[1]
title.text = "3. 연구 방법론"

content.text_frame.text = "1. 데이터 전처리"
p = content.text_frame.add_paragraph()
p.text = "StandardScaler를 사용하여 모든 특성의 스케일을 표준화."
p.level = 1

content.text_frame.add_paragraph().text = "2. 모델링 시나리오"
p = content.text_frame.add_paragraph()
p.text = "시나리오 A (PCA 미적용): 13개의 원본 특성을 모두 사용."
p.level = 1
p = content.text_frame.add_paragraph()
p.text = "시나리오 B (PCA 적용): 원본 데이터 분산의 95%를 보존하는 주성분을 추출 (13개 -> 9개)."
p.level = 1

content.text_frame.add_paragraph().text = "3. 비교 모델"
p = content.text_frame.add_paragraph()
p.text = "RandomForest, XGBoost, LightGBM, CatBoost"
p.level = 1

content.text_frame.add_paragraph().text = "4. 성능 평가 지표"
p = content.text_frame.add_paragraph()
p.text = "MAE (Mean Absolute Error), MSE (Mean Squared Error), R² (결정 계수)"
p.level = 1

# --- Slide 5: Result 1 (RF PCA vs No-PCA) ---
slide_layout = prs.slide_layouts[5]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
title.text = "4. 결과 (1): RandomForest의 PCA 적용 전/후 비교"

# Add plot
left = Inches(1.5)
top = Inches(1.8)
height = Inches(4.5)
pic = slide.shapes.add_picture(plot1_path, left, top, height=height)

# Add text box for interpretation
txBox = slide.shapes.add_textbox(Inches(1), Inches(6.0), Inches(8), Inches(1.2))
tf = txBox.text_frame
tf.text = "분석 결과"
p = tf.add_paragraph()
p.text = "PCA를 적용하지 않았을 때(R²=0.892)가 적용했을 때(R²=0.777)보다 월등히 높은 성능을 보임."
p.font.size = Pt(20)
p = tf.add_paragraph()
p.text = "→ 차원 축소 과정에서 손실된 정보가 모델 예측에 중요한 역할을 했음을 시사."
p.font.size = Pt(20)


# --- Slide 6: Result 2 (Boosting R2) ---
slide_layout = prs.slide_layouts[5]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
title.text = "5. 결과 (2): 주요 부스팅 모델 성능 비교 (R²)"

# Add plot
left = Inches(1)
top = Inches(1.8)
height = Inches(4.5)
pic = slide.shapes.add_picture(plot2_path, left, top, height=height)

# Add text box for interpretation
txBox = slide.shapes.add_textbox(Inches(1), Inches(6.0), Inches(8), Inches(1.2))
tf = txBox.text_frame
tf.text = "분석 결과 (결정계수 R²)"
p = tf.add_paragraph()
p.text = "PCA를 적용하지 않은 데이터에서 XGBoost가 0.906으로 가장 높은 R² 점수를 기록."
p.font.size = Pt(20)
p = tf.add_paragraph()
p.text = "→ 세 모델 모두 준수한 성능을 보였으나, XGBoost가 데이터의 분산을 가장 잘 설명함."
p.font.size = Pt(20)

# --- Slide 7: Result 3 (Boosting MAE) ---
slide_layout = prs.slide_layouts[5]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
title.text = "6. 결과 (3): 주요 부스팅 모델 성능 비교 (MAE)"

# Add plot
left = Inches(1)
top = Inches(1.8)
height = Inches(4.5)
pic = slide.shapes.add_picture(plot3_path, left, top, height=height)

# Add text box for interpretation
txBox = slide.shapes.add_textbox(Inches(1), Inches(6.0), Inches(8), Inches(1.2))
tf = txBox.text_frame
tf.text = "분석 결과 (평균 절대 오차 MAE)"
p = tf.add_paragraph()
p.text = "CatBoost가 1.771로 가장 낮은 MAE를 보여, 실제 값과 예측 값의 차이가 가장 적었음."
p.font.size = Pt(20)
p = tf.add_paragraph()
p.text = "→ 모델의 안정성과 실제 예측 오차 측면에서 CatBoost가 가장 우수함을 의미."
p.font.size = Pt(20)


# --- Slide 8: Conclusion ---
slide_layout = prs.slide_layouts[1]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
content = slide.placeholders[1]
title.text = "7. 결론 및 제언"

content.text_frame.text = "결론"
p = content.text_frame.add_paragraph()
p.text = "본 연구에서 보스턴 주택 가격 데이터에 RandomForest 모델을 적용할 경우, PCA를 통한 차원 축소는 오히려 성능 저하의 원인이 됨."
p.level = 1
p = content.text_frame.add_paragraph()
p.text = "원본 특성을 모두 사용한 부스팅 계열 모델(XGBoost, CatBoost)들이 가장 우수한 예측 성능을 보임."
p.level = 1

content.text_frame.add_paragraph().text = "결론 및 시사점"
p = content.text_frame.add_paragraph()
p.text = "PCA는 항상 성능 향상을 보장하지 않으며, 데이터셋의 특성과 적용 모델에 따라 효과가 달라질 수 있다."
p.level = 1
p = content.text_frame.add_paragraph()
p.text = "따라서, 차원 축소 기법을 적용하기 전, 원본 데이터를 활용한 베이스라인 모델의 성능을 먼저 평가하고, 기법 적용 후의 성능 변화를 반드시 비교/검증하는 과정이 필수적이다."
p.level = 1

# --- Slide 9: Thank You ---
slide_layout = prs.slide_layouts[5]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
title.text = "감사합니다"

txBox = slide.shapes.add_textbox(Inches(2), Inches(3.0), Inches(6), Inches(1))
tf = txBox.text_frame
p = tf.add_paragraph()
p.text = "Q & A"
p.font.size = Pt(44)
p.font.bold = True
p.alignment = PP_ALIGN.CENTER


# --- Save Presentation ---
prs.save(output_pptx_path)

print(f"Presentation saved to {output_pptx_path}")