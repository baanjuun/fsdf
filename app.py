import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# 1. 화면 기본 설정
st.set_page_config(page_title="성적 분석 및 예측", page_icon="📈")
st.title("📈 학생 성적 분석 및 기말고사 예측 앱")
st.write("CSV 파일을 업로드하면 데이터를 분석하고, 인공지능이 기말고사 점수를 예측해 줍니다!")

# 💡 초보자를 위한 팁: 이 앱이 작동하려면 CSV 파일에 
# 'attendance'(출석), 'assignment'(과제), 'midterm'(중간), 'final'(기말) 열(column)이 있어야 합니다.

st.divider() # 구분선

# 2. 파일 업로드 기능
uploaded_file = st.file_uploader("학생 성적 데이터(CSV 파일)를 업로드하세요.", type="csv")

if uploaded_file is not None:
    # 3. 데이터 불러오기 및 기본 정보 출력
    df = pd.read_csv(uploaded_file)
    
    st.subheader("📂 1. 데이터 미리보기")
    st.dataframe(df) # 업로드한 데이터를 표 형태로 보여줍니다.
    
    st.subheader("📊 2. 데이터 요약 통계")
    # 숫자형 데이터만 골라서 평균, 최댓값, 최솟값을 계산합니다.
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    
    # 계산된 통계를 하나의 데이터프레임으로 묶어서 깔끔하게 보여줍니다.
    stats_df = pd.DataFrame({
        "평균(Mean)": numeric_df.mean(),
        "최댓값(Max)": numeric_df.max(),
        "최솟값(Min)": numeric_df.min()
    })
    st.dataframe(stats_df)
    
    st.subheader("📉 3. 데이터 시각화")
    st.write("**과목(항목)별 평균 점수**")
    # Streamlit에 내장된 막대 그래프 기능으로 평균값을 쉽게 그립니다.
    st.bar_chart(numeric_df.mean())
    
    # 산점도 그리기 (중간고사와 기말고사 점수의 관계)
    if 'midterm' in df.columns and 'final' in df.columns:
        st.write("**중간고사(midterm)와 기말고사(final) 점수 분포 (산점도)**")
        st.scatter_chart(df, x='midterm', y='final')
    else:
        st.info("데이터에 'midterm' 또는 'final' 열이 없어서 산점도를 그릴 수 없습니다.")
        
    st.divider()

    # 4. 머신러닝 모델 학습 (선형 회귀)
    st.subheader("🤖 4. 기말고사 점수 예측 모델 학습")
    
    # 학습에 필요한 열이 데이터에 모두 있는지 확인합니다.
    required_columns = ['attendance', 'assignment', 'midterm', 'final']
    if all(col in df.columns for col in required_columns):
        
        # 문제(X)와 정답(y) 나누기
        X = df[['attendance', 'assignment', 'midterm']] # 원인(특성) 데이터
        y = df['final'] # 결과(타겟) 데이터
        
        # 전체 데이터를 학습용(80%)과 테스트용(20%)으로 분리합니다.
        # random_state=42는 매번 섞일 때 동일한 결과를 얻기 위해 설정하는 난수 고정값입니다.
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 선형 회귀 모델 생성 및 학습
        model = LinearRegression()
        model.fit(X_train, y_train) # 학습 데이터로 공부시킵니다.
        
        # 테스트 데이터로 예측해보기
        predictions = model.predict(X_test)
        
        # 실제값과 예측값의 차이(오차)를 계산합니다. (MAE: 평균 절대 오차)
        mae = mean_absolute_error(y_test, predictions)
        
        st.success("모델 학습이 완료되었습니다!")
        st.write(f"**모델의 평균 절대 오차(MAE):** {mae:.2f} 점")
        st.write("(MAE가 작을수록 예측을 정확하게 한다는 의미입니다.)")
        
        # 실제 기말고사 점수와 모델이 예측한 점수를 표로 비교합니다.
        result_df = pd.DataFrame({
            "실제 기말점수": y_test.values, # y_test는 시리즈 형태이므로 values로 값만 가져옵니다.
            "AI 예측점수": predictions
        })
        st.write("**[테스트 데이터 예측 결과 비교]**")
        st.dataframe(result_df)
        
        st.divider()
        
        # 5. 사용자가 직접 값을 입력하여 예측해보기
        st.subheader("🔮 5. 내 기말고사 점수 예측해보기")
        st.write("내 현재 점수를 입력하면 AI가 기말고사 점수를 예측해 줍니다!")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            my_attendance = st.number_input("출석 점수", min_value=0, max_value=100, value=80)
        with col2:
            my_assignment = st.number_input("과제 점수", min_value=0, max_value=100, value=80)
        with col3:
            my_midterm = st.number_input("중간고사 점수", min_value=0, max_value=100, value=80)
            
        if st.button("점수 예측하기"):
            # 입력받은 3개의 값을 모델에 넣기 위해 2차원 리스트 형태 [[출석, 과제, 중간]] 로 만듭니다.
            my_pred = model.predict([[my_attendance, my_assignment, my_midterm]])
            
            # 예측된 점수를 크게 출력합니다.
            st.info(f"🎉 **예측된 기말고사 점수:** {my_pred[0]:.2f} 점")
            
    else:
        # 필요한 열이 없을 경우 에러 메시지를 띄웁니다.
        st.error(f"데이터에 다음 열이 모두 포함되어 있어야 학습할 수 있습니다: {required_columns}")

else:
    st.info("👈 먼저 학생 성적 데이터를 업로드해 주세요.")