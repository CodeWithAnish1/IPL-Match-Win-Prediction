import streamlit as st
import pickle
import pandas as pd
import base64

st.set_page_config(
    page_title="IPL Win Predictor",
    page_icon="🏏",
    layout="wide"
)

# Load background image
with open("ipl2.png", "rb") as img:
    encoded = base64.b64encode(img.read()).decode()

# Load CSS
with open("style.css") as f:
    css = f.read()

st.markdown(
    f"""
    <style>
    {css}

    /* IPL Background */
    [data-testid="stAppViewContainer"] {{
        background-image:
            linear-gradient(
                rgba(5, 8, 22, 0.60),
                rgba(5, 8, 22, 0.75)
            ),
            url("data:image/png;base64,{encoded}");

        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}

    [data-testid="stHeader"] {{
        background: transparent;
    }}

    </style>
    """,
    unsafe_allow_html=True
)


teams = ['Sunrisers Hyderabad',
 'Mumbai Indians',
 'Royal Challengers Bangalore',
 'Kolkata Knight Riders',
 'Kings XI Punjab',
 'Chennai Super Kings',
 'Rajasthan Royals',
 'Delhi Capitals']

cities = ['Hyderabad', 'Bangalore', 'Mumbai', 'Indore', 'Kolkata', 'Delhi',
       'Chandigarh', 'Jaipur', 'Chennai', 'Cape Town', 'Port Elizabeth',
       'Durban', 'Centurion', 'East London', 'Johannesburg', 'Kimberley',
       'Bloemfontein', 'Ahmedabad', 'Cuttack', 'Nagpur', 'Dharamsala',
       'Visakhapatnam', 'Pune', 'Raipur', 'Ranchi', 'Abu Dhabi',
       'Sharjah', 'Mohali', 'Bengaluru']


#page title
st.set_page_config(
    page_title="IPL Win Predictor",
    page_icon="🏏",
    layout="wide"
)

# loading the model 
pipe = pickle.load(open('IPL_Model_Logistic.pkl', 'rb'))



st.title('IPL Win Predictor')

col1, col2 = st.columns(2)

with col1:
    batting_team = st.selectbox('Select the batting team',sorted(teams))
with col2:
    bowling_team = st.selectbox('Select the bowling team',sorted(teams))

selected_city = st.selectbox('Select host city',sorted(cities))

target = st.number_input('Target', min_value=0, step=1, format='%d')


# Score , over , wickets 
col3, col4, col5 = st.columns(3)
with col3:
    score = st.number_input('Score', min_value=0, step=1, format='%d')

with col4:
    overs_options = []
    for i in range(20):
        for j in range(6):
            overs_options.append(float(f"{i}.{j}"))

    overs = st.selectbox("Overs completed", overs_options)

with col5:
    wickets = st.number_input('Wickets out', min_value=0, max_value=10, step=1, format='%d')



# if button clicked:-
if st.button('Predict Probability'):
    runs_left = target - score
    # balls left 
    overs_int = int(overs)    
    balls = round((overs - overs_int) * 10)       # (2.3-2)*10= 3 balls
    balls_left = 120 - ((overs_int*6) + balls)
    #
    wickets = 10 - wickets
    crr = score/overs
    rrr = (runs_left*6)/balls_left


    input_df = pd.DataFrame({'batting_team':[batting_team],'bowling_team':[bowling_team],'city':[selected_city],'runs_left':[runs_left],'balls_left':[balls_left],'wickets':[wickets],'total_runs_x':[target],'crr':[crr],'rrr':[rrr]})

    result = pipe.predict_proba(input_df)

    # converting in to percentage (loss-00 and bowling team)
    loss = result[0][0]
    win = result[0][1]
    st.header(bowling_team + "-" + str(round(loss*100)) +"%" )     
    st.header(batting_team + "-" + str(round(win*100)) +"%")     
    