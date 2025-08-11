from flask import Flask, request, render_template
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')

app = Flask(__name__)

# Load and preprocess dataset
data = pd.read_csv('ipl_data.csv')
data['Year'] = pd.to_datetime(data['Year'], format='%Y', errors='coerce')
data.dropna(subset=['Year'], inplace=True)

data['Year'] = data['Year'].dt.year

numerical_cols = [
    'Matches_Batted', 'Not_Outs', 'Runs_Scored', 'Highest_Score', 'Batting_Average',
    'Balls_Faced', 'Batting_Strike_Rate', 'Centuries', 'Half_Centuries', 'Fours', 'Sixes',
    'Catches_Taken', 'Stumpings', 'Matches_Bowled', 'Balls_Bowled', 'Runs_Conceded',
    'Wickets_Taken', 'Best_Bowling_Match', 'Bowling_Average', 'Economy_Rate',
    'Bowling_Strike_Rate', 'Four_Wicket_Hauls', 'Five_Wicket_Hauls'
]

for col in numerical_cols:
    data[col] = pd.to_numeric(data[col].astype(str).str.replace(r'\\*', '', regex=True), errors='coerce').fillna(0)

data['Boundary_Percentage'] = ((4 * data['Fours'] + 6 * data['Sixes']) / data['Runs_Scored'].replace(0, np.nan)) * 100
data['Boundary_Percentage'].fillna(0, inplace=True)

batting_features = [
    'Matches_Batted', 'Balls_Faced', 'Batting_Average', 'Batting_Strike_Rate',
    'Centuries', 'Half_Centuries', 'Fours', 'Sixes', 'Boundary_Percentage'
]
bowling_features = [
    'Matches_Bowled', 'Balls_Bowled', 'Runs_Conceded', 'Wickets_Taken', 'Bowling_Average',
    'Economy_Rate', 'Bowling_Strike_Rate', 'Five_Wicket_Hauls'
]
batting_target = ['Runs_Scored', 'Batting_Strike_Rate', 'Boundary_Percentage']
bowling_target = ['Wickets_Taken', 'Economy_Rate', 'Bowling_Strike_Rate']

X_batting = data[batting_features]
y_batting = data[batting_target]
X_bowling = data[bowling_features]
y_bowling = data[bowling_target]

X_batting_train, X_batting_test, y_batting_train, y_batting_test = train_test_split(
    X_batting, y_batting, test_size=0.2, random_state=42
)
X_bowling_train, X_bowling_test, y_bowling_train, y_bowling_test = train_test_split(
    X_bowling, y_bowling, test_size=0.2, random_state=42
)

xgb_batting_model = MultiOutputRegressor(xgb.XGBRegressor(n_estimators=100, random_state=42))
xgb_bowling_model = MultiOutputRegressor(xgb.XGBRegressor(n_estimators=100, random_state=42))

xgb_batting_model.fit(X_batting_train, y_batting_train)
xgb_bowling_model.fit(X_bowling_train, y_bowling_train)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict_performance', methods=['POST'])
def predict():
    player_name = request.form['playerName']
    stat_type = request.form['statsType']

    player_data = data[data['Player_Name'] == player_name]
    if player_data.empty:
        return render_template('error.html', message=f"Player {player_name} not found in the dataset.")
    
    player_data = player_data[player_data['Year'] < 2025]
    if player_data.empty:
        return render_template('error.html', message=f"No historical data available for {player_name}.")

    player_data = player_data.sort_values(by='Year')

    if stat_type == 'batting':
        model = xgb_batting_model
        features = batting_features
        target = batting_target
    elif stat_type == 'bowling':
        model = xgb_bowling_model
        features = bowling_features
        target = bowling_target
    else:
        return render_template('error.html', message="Invalid stat type. Choose 'batting' or 'bowling'.")

    player_avg = player_data[features].mean().values.reshape(1, -1)
    prediction = model.predict(player_avg).flatten()

    rounded_prediction = {
        col: round(pred) if col in ['Runs_Scored', 'Wickets_Taken'] else round(pred, 2)
        for col, pred in zip(target, prediction)
    }

    past_data_fig = px.bar(player_data, x='Year', y=target, title=f"{player_name} Past Performance ({stat_type})")
    past_data_graph = past_data_fig.to_html(full_html=False, include_plotlyjs='cdn')

    pred_df = pd.DataFrame({'Year': [2025], **rounded_prediction})
    combined_df = pd.concat([player_data[['Year'] + target], pred_df], ignore_index=True)
    
    predicted_fig = px.line(combined_df, x='Year', y=target, markers=True, title=f"{player_name} Predicted Performance (2025)")
    predicted_graph = predicted_fig.to_html(full_html=False, include_plotlyjs='cdn')

    return render_template('result.html', player_name=player_name, stat_type=stat_type, 
                           prediction=rounded_prediction, past_data_graph=past_data_graph, 
                           predicted_graph=predicted_graph)

if __name__ == '__main__':
    app.run(debug=True)
