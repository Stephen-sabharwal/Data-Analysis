# exploratory_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set visual style
plt.style.use('seaborn-v0_8')
sns.set_palette("colorblind")
plt.rcParams['figure.figsize'] = (10, 6)

print("Loading cleaned data...")
bat_landings = pd.read_csv('cleaned_bat_landings.csv')
obs_periods = pd.read_csv('cleaned_obs_periods.csv')

# Convert datetime columns that were saved as strings
datetime_cols = ['start_time', 'rat_period_start', 'rat_period_end', 'sunset_time']
for col in datetime_cols:
    if col in bat_landings.columns:
        bat_landings[col] = pd.to_datetime(bat_landings[col])

obs_periods['time'] = pd.to_datetime(obs_periods['time'])

print("✅ Data loaded successfully!")
print(f"Bat landings shape: {bat_landings.shape}")
print(f"Observation periods shape: {obs_periods.shape}")

# --- Visualization 1: Bat Vigilance vs. Rat Arrival Time ---
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(bat_landings['seconds_after_rat_arrival'], bat_landings['bat_landing_to_food'], 
            alpha=0.6, c=bat_landings['risk'], cmap='viridis')
plt.xlabel('Seconds After Rat Arrival')
plt.ylabel('Time to Approach Food (seconds)')
plt.title('Bat Vigilance vs. Rat Arrival Time\n(Color = Risk Behavior)')
plt.colorbar(label='Risk Taking (1=Yes)')

plt.subplot(1, 2, 2)
# Filter out extreme values for better visualization
filtered_data = bat_landings[bat_landings['bat_landing_to_food'] < 60]
sns.boxplot(x='risk', y='bat_landing_to_food', data=filtered_data)
plt.xlabel('Risk Taking Behavior (0=Avoidance, 1=Risk)')
plt.ylabel('Time to Approach Food (seconds)')
plt.title('Vigilance by Risk Behavior')

plt.tight_layout()
plt.savefig('vigilance_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# --- Visualization 2: Success Rate by Behavior ---
risk_reward_summary = bat_landings.groupby('risk')['reward'].agg(['mean', 'count'])
print("\nSuccess Rate by Risk Behavior:")
print(risk_reward_summary)

plt.figure(figsize=(8, 6))
sns.barplot(x='risk', y='reward', data=bat_landings, estimator=np.mean)
plt.xlabel('Risk Taking Behavior (0=Avoidance, 1=Risk)')
plt.ylabel('Success Rate')
plt.title('Foraging Success by Risk Behavior')
plt.ylim(0, 1)
plt.savefig('success_rate.png', dpi=300, bbox_inches='tight')
plt.show()

# --- Visualization 3: Rat Activity Patterns ---
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
# Plot rat activity over time (using observation periods)
obs_periods['date'] = obs_periods['time'].dt.date
daily_rats = obs_periods.groupby('date')['rat_arrival_number'].sum()
daily_rats.plot()
plt.xlabel('Date')
plt.ylabel('Daily Rat Arrivals')
plt.title('Rat Activity Over Time')
plt.xticks(rotation=45)

plt.subplot(1, 2, 2)
# Plot bat vs rat activity correlation
sns.scatterplot(x='rat_arrival_number', y='bat_landing_number', data=obs_periods, alpha=0.6)
plt.xlabel('Rat Arrivals per 30-min')
plt.ylabel('Bat Landings per 30-min')
plt.title('Bat vs Rat Activity Correlation')

plt.tight_layout()
plt.savefig('rat_activity_patterns.png', dpi=300, bbox_inches='tight')
plt.show()

# --- Statistical Tests ---
print("\n" + "="*50)
print("STATISTICAL TESTS FOR INVESTIGATION A")
print("="*50)

# Test 1: Does time since rat arrival affect vigilance?
# Correlation between seconds_after_rat_arrival and bat_landing_to_food
corr, p_value = stats.pearsonr(bat_landings['seconds_after_rat_arrival'], 
                              bat_landings['bat_landing_to_food'])
print(f"\n1. Correlation between rat arrival time and bat vigilance:")
print(f"   Pearson r = {corr:.3f}, p-value = {p_value:.4f}")
if p_value < 0.05:
    print("   ✅ Significant relationship found!")
else:
    print("   ❌ No significant relationship found.")

# Test 2: Is risk-taking behavior more successful?
# Chi-squared test between risk and reward
contingency_table = pd.crosstab(bat_landings['risk'], bat_landings['reward'])
chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
print(f"\n2. Chi-squared test for risk vs reward:")
print(f"   Chi2 = {chi2:.3f}, p-value = {p_value:.4f}")
if p_value < 0.05:
    print("   ✅ Reward outcome depends on risk-taking behavior!")
else:
    print("   ❌ No evidence that reward depends on risk-taking behavior.")

# Test 3: Do bats forage differently based on rat duration?
# Compare vigilance for short vs long rat visits
median_duration = bat_landings['rat_duration'].median()
short_visits = bat_landings[bat_landings['rat_duration'] < median_duration]['bat_landing_to_food']
long_visits = bat_landings[bat_landings['rat_duration'] >= median_duration]['bat_landing_to_food']

t_stat, p_value = stats.mannwhitneyu(short_visits, long_visits, alternative='two-sided')
print(f"\n3. Mann-Whitney U test: Vigilance by rat visit duration:")
print(f"   U = {t_stat:.3f}, p-value = {p_value:.4f}")
if p_value < 0.05:
    print("   ✅ Significant difference in vigilance based on rat visit duration!")
else:
    print("   ❌ No difference in vigilance based on rat visit duration.")

print("\n✅ Analysis complete! Check the generated PNG files for visualizations.")