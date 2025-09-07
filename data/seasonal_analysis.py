# seasonal_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Set visual style
plt.style.use('seaborn-v0_8')
sns.set_palette("colorblind")
plt.rcParams['figure.figsize'] = (10, 6)

print("Loading cleaned data for seasonal analysis...")
bat_landings = pd.read_csv('cleaned_bat_landings.csv')

print("✅ Data loaded successfully!")
print("\nSeason value counts:")
print(bat_landings['season'].value_counts())
print(f"\n0 = Winter, 1 = Spring")

# --- Analysis 1: Compare Success Rate by Season ---
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
# Group by both season AND risk to see the interaction
season_risk_success = bat_landings.groupby(['season', 'risk'])['reward'].mean().unstack()
season_risk_success.plot(kind='bar')
plt.title('Success Rate by Season and Risk Behavior')
plt.xlabel('Season (0=Winter, 1=Spring)')
plt.ylabel('Success Rate')
plt.legend(['Risk-Avoidance', 'Risk-Taking'])
plt.xticks(rotation=0)

plt.subplot(1, 2, 2)
# Compare overall vigilance by season
sns.boxplot(x='season', y='bat_landing_to_food', data=bat_landings)
plt.title('Vigilance (Time to Approach Food) by Season')
plt.xlabel('Season (0=Winter, 1=Spring)')
plt.ylabel('Time to Approach Food (seconds)')

plt.tight_layout()
plt.savefig('seasonal_behavior.png', dpi=300, bbox_inches='tight')
plt.show()

# --- Analysis 2: Compare Rat Activity by Season ---
# First, let's see if rat activity differs by season in the landing data
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
sns.boxplot(x='season', y='rat_duration', data=bat_landings)
plt.title('Rat Visit Duration by Season')
plt.xlabel('Season (0=Winter, 1=Spring)')
plt.ylabel('Rat Duration (seconds)')

plt.subplot(1, 2, 2)
sns.boxplot(x='season', y='seconds_after_rat_arrival', data=bat_landings)
plt.title('Time of Bat Landing After Rat Arrival by Season')
plt.xlabel('Season (0=Winter, 1=Spring)')
plt.ylabel('Seconds After Rat Arrival')

plt.tight_layout()
plt.savefig('seasonal_rat_activity.png', dpi=300, bbox_inches='tight')
plt.show()

# --- Statistical Tests for Investigation B ---
print("\n" + "="*50)
print("STATISTICAL TESTS FOR INVESTIGATION B")
print("="*50)

# Test 1: Does success rate differ by season?
winter_success = bat_landings[bat_landings['season'] == 0]['reward']
spring_success = bat_landings[bat_landings['season'] == 1]['reward']

t_stat, p_value = stats.mannwhitneyu(winter_success, spring_success, alternative='two-sided')
print(f"\n1. Mann-Whitney U test: Success rate by season:")
print(f"   U = {t_stat:.3f}, p-value = {p_value:.4f}")
if p_value < 0.05:
    print("   ✅ Significant difference in success rate between seasons!")
else:
    print("   ❌ No significant difference in success rate between seasons.")

# Test 2: Does risk-taking behavior differ by season?
contingency_table = pd.crosstab(bat_landings['season'], bat_landings['risk'])
chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
print(f"\n2. Chi-squared test: Risk behavior by season:")
print(f"   Chi2 = {chi2:.3f}, p-value = {p_value:.4f}")
if p_value < 0.05:
    print("   ✅ Risk-taking behavior differs between seasons!")
else:
    print("   ❌ No difference in risk-taking behavior between seasons.")

# Test 3: Does vigilance differ by season?
winter_vigilance = bat_landings[bat_landings['season'] == 0]['bat_landing_to_food']
spring_vigilance = bat_landings[bat_landings['season'] == 1]['bat_landing_to_food']

t_stat, p_value = stats.mannwhitneyu(winter_vigilance, spring_vigilance, alternative='two-sided')
print(f"\n3. Mann-Whitney U test: Vigilance by season:")
print(f"   U = {t_stat:.3f}, p-value = {p_value:.4f}")
if p_value < 0.05:
    print("   ✅ Significant difference in vigilance between seasons!")
else:
    print("   ❌ No significant difference in vigilance between seasons.")

# Show summary statistics by season
print(f"\n4. Summary Statistics by Season:")
print("\nWinter (0) Summary:")
print(bat_landings[bat_landings['season'] == 0]['reward'].describe())
print("\nSpring (1) Summary:")
print(bat_landings[bat_landings['season'] == 1]['reward'].describe())

print("\n✅ Seasonal analysis complete! Check the generated PNG files.")