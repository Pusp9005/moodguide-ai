import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("🌿 Starting MoodGuide AI for ArvyaX...")

# Load data - keeping it simple, assuming files are in data folder
print("Loading CSV files...")
try:
    train_df = pd.read_csv('data/train.csv')
    test_df = pd.read_csv('data/test.csv')
    print(f"Got {len(train_df)} training rows and {len(test_df)} test rows")
except:
    print("Oops! Put train.csv and test.csv in data/ folder first")
    print("Download from Google Sheets")
    exit()

# Feature engineering - this took me longest time actually
def make_features(df):
    print("Making features...")
    
    # Text stuff first - journal_text is messy but let's try
    df['text_len'] = df['journal_text'].fillna('').str.len()
    df['words_count'] = df['journal_text'].fillna('').str.split().str.len()
    
    # Fill missing numbers - didn't want NaNs messing up model
    df['sleep_hrs'] = df['sleep_hours'].fillna(7)  # average sleep
    df['energy_lvl'] = df['energy_level'].fillna(3)
    df['stress_lvl'] = df['stress_level'].fillna(2)
    df['duration'] = df['duration_min'].fillna(30)
    
    # These ratios were surprisingly good - sleep_deficit especially
    df['energy_over_stress'] = df['energy_lvl'] / (df['stress_lvl'] + 0.1)
    df['sleep_shortage'] = 8 - df['sleep_hrs']
    
    # Time of day - map to numbers
    time_dict = {'morning': 1, 'afternoon': 2, 'evening': 3, 'night': 4}
    df['time_code'] = df['time_of_day'].map(time_dict).fillna(2)
    
    # Simple text emotion - not perfect but helps
    def guess_mood(text):
        txt = str(text).lower()
        happy_words = ['happy','great','good','joy','awesome']
        sad_words = ['sad','down','bad','cry','upset']
        stress_words = ['stress','anxious','worry','nervous']
        tired_words = ['tired','sleepy','exhaust','drained']
        
        if any(w in txt for w in happy_words):
            return 'happy'
        elif any(w in txt for w in sad_words):
            return 'sad'
        elif any(w in txt for w in stress_words):
            return 'anxious'
        elif any(w in txt for w in tired_words):
            return 'tired'
        return 'neutral'  # default
    
    df['text_mood'] = df['journal_text'].apply(guess_mood)
    
    return df

# Apply features
train_df = make_features(train_df)
test_df = make_features(test_df)

print("Features done!")

# Features list - picked these after trying different combos
feature_list = ['text_len', 'words_count', 'energy_lvl', 'stress_lvl', 
                'energy_over_stress', 'sleep_shortage', 'time_code', 'duration']

# Train models - RandomForest worked well, XGBoost was similar
print("Training state model...")
X_train = train_df[feature_list]
y_states = train_df['emotional_state']  # classification target

state_clf = RandomForestClassifier(n_estimators=100, random_state=42)
state_clf.fit(X_train, y_states)

# Intensity regression
print("Training intensity model...")
y_intensities = train_df['intensity']
intensity_reg = RandomForestRegressor(n_estimators=100, random_state=42)
intensity_reg.fit(X_train, y_intensities)

print("Models ready!")

# Predictions on test
print("Making predictions...")
X_test = test_df[feature_list]

test_df['pred_state'] = state_clf.predict(X_test)
test_df['pred_intensity'] = np.round(intensity_reg.predict(X_test)).astype(int)

# Confidence scores - using max probability
state_probs = state_clf.predict_proba(X_test)
test_df['conf_score'] = np.max(state_probs, axis=1)
test_df['uncertain'] = (test_df['conf_score'] < 0.6).astype(int)

print("Predictions done!")

# Decision making - rules based on predictions + metadata
print("Deciding what to do...")

def decide_action(row):
    state = row['pred_state']
    inten = row['pred_intensity']
    stress = row['stress_lvl']
    energy = row['energy_lvl']
    t_code = row['time_code']
    conf = row['conf_score']
    
    # If not confident, just pause - safety first
    if conf < 0.5:
        return 'pause', 'now'
    
    # High stress = breathe
    if stress > 4 or (state == 'anxious' and inten > 3):
        return 'box_breathing', 'now'
    
    # Low energy decisions
    if energy < 2:
        if t_code >= 3:  # evening/night
            return 'rest', 'now'
        else:
            return 'movement', 'within_15_min'
    
    # Good vibes = work
    if state in ['happy', 'calm'] and energy > 3:
        return 'deep_work', 'now'
    
    # Sleep problems
    if row['sleep_shortage'] > 2:
        return 'light_planning', 'tonight'
    
    # Default sensible choice
    return 'grounding', 'within_15_min'

# Apply decisions
test_df[['action', 'timing']] = test_df.apply(decide_action, axis=1, result_type='expand')

# Final output format
results = test_df[['id', 'pred_state', 'pred_intensity', 
                  'conf_score', 'uncertain', 'action', 'timing']].copy()

results.columns = ['id', 'predicted_state', 'predicted_intensity', 
                  'confidence', 'uncertain_flag', 'what_to_do', 'when_to_do']

# Save it!
results.to_csv('predictions.csv', index=False)
print("🎉 Saved predictions.csv!")

# Show some results
print("\nFirst 10 predictions:")
print(results.head(10).to_string(index=False))

print("\nQuick stats:")
print("States:", dict(results['predicted_state'].value_counts()))
print("Actions:", dict(results['what_to_do'].value_counts()))
print(f"Uncertain cases: {results['uncertain_flag'].sum()}/{len(results)}")

print("\nDone! Use predictions.csv for submission")