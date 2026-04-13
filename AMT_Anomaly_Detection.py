import pandas as pd
import time
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

car_transmission_log = pd.read_csv('/Users/bimsaraserasinghe/Downloads/AI CW/Dataset/AMT Anomaly Dataset.csv')
print("Car Transmission Log loaded successfully! Total readings:", len(car_transmission_log))

def guardian_rules(current_reading):
    start_time = time.time()
    if current_reading['clutch_temp_c'] > 120 or current_reading['delay_ms'] > 150:
        problem_level = "Severe"
        fix_suggestion = "CLUTCH_PRESSURE_RECALIB"
    elif current_reading['torque_var_pct'] > 5.0 or current_reading['rpm_diff'] > 100:
        problem_level = "Moderate"
        fix_suggestion = "TORQUE_REDISTRIBUTION"
    elif current_reading['delay_ms'] > 110:
        problem_level = "Moderate"
        fix_suggestion = "SHIFT_TIMING_ADJUST"
    else:
        problem_level = "Normal"
        fix_suggestion = "NO_ACTION"
    time_taken = time.time() - start_time
    return problem_level, fix_suggestion, round(time_taken, 6)

def fuzzy_brain(current_reading):
    start_time = time.time()
    heat_score = min(max((current_reading['clutch_temp_c'] - 80) / 60, 0), 1)
    delay_score = min(max((current_reading['delay_ms'] - 70) / 100, 0), 1)
    shake_score = min(max((current_reading['torque_var_pct'] - 2) / 10, 0), 1)
    spin_score = min(max((current_reading['rpm_diff'] - 40) / 100, 0), 1)
    total_danger_score = (heat_score + delay_score + shake_score + spin_score) / 4
    if total_danger_score > 0.7:
        problem_level = "Severe"
        fix_suggestion = "CLUTCH_PRESSURE_RECALIB"
    elif total_danger_score > 0.4:
        problem_level = "Moderate"
        fix_suggestion = "TORQUE_REDISTRIBUTION" if current_reading['torque_var_pct'] > 5 else "SHIFT_TIMING_ADJUST"
    else:
        problem_level = "Normal"
        fix_suggestion = "NO_ACTION"
    time_taken = time.time() - start_time
    return problem_level, fix_suggestion, round(time_taken, 6)

sensor_features = car_transmission_log[['delay_ms', 'clutch_temp_c', 'torque_var_pct', 'rpm_diff']]
correct_actions = car_transmission_log['action']

X_train, X_test, y_train, y_test = train_test_split(sensor_features, correct_actions, test_size=0.3, random_state=42)
smart_learner = KNeighborsClassifier(n_neighbors=3)
smart_learner.fit(X_train, y_train)

def ai_detective(current_reading):
    start_time = time.time()
    single_reading = [[current_reading['delay_ms'], current_reading['clutch_temp_c'], current_reading['torque_var_pct'], current_reading['rpm_diff']]]
    predicted_fix = smart_learner.predict(single_reading)[0]
    if predicted_fix in ["CLUTCH_PRESSURE_RECALIB", "RPM_SYNC"]:
        problem_level = "Severe"
    elif predicted_fix in ["TORQUE_REDISTRIBUTION", "SHIFT_TIMING_ADJUST"]:
        problem_level = "Moderate"
    else:
        problem_level = "Normal"
    time_taken = time.time() - start_time
    return problem_level, predicted_fix, round(time_taken, 6)

total_guardian_time = 0
total_fuzzy_time = 0
total_detective_time = 0
correct_guardian = 0
correct_fuzzy = 0
correct_detective = 0

print("Testing all 60 readings with three systems...")

for index, current_reading in car_transmission_log.iterrows():
    level_g, fix_g, time_g = guardian_rules(current_reading)
    total_guardian_time += time_g
    if level_g == current_reading['severity'] and fix_g == current_reading['action']:
        correct_guardian += 1
    
    level_f, fix_f, time_f = fuzzy_brain(current_reading)
    total_fuzzy_time += time_f
    if level_f == current_reading['severity'] and fix_f == current_reading['action']:
        correct_fuzzy += 1
    
    level_d, fix_d, time_d = ai_detective(current_reading)
    total_detective_time += time_d
    if level_d == current_reading['severity'] and fix_d == current_reading['action']:
        correct_detective += 1

print("=== FINAL COMPARISON OF THREE SYSTEMS ===")
print("Guardian Rules     Avg time:", round(total_guardian_time/len(car_transmission_log), 6), "sec | Accuracy:", correct_guardian, "/", len(car_transmission_log))
print("Fuzzy Brain        Avg time:", round(total_fuzzy_time/len(car_transmission_log), 6), "sec | Accuracy:", correct_fuzzy, "/", len(car_transmission_log))
print("AI Detective       Avg time:", round(total_detective_time/len(car_transmission_log), 6), "sec | Accuracy:", correct_detective, "/", len(car_transmission_log))