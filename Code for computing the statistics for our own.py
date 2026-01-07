#Code for computing the statistics for our own data (Average Hourly Electricity Consumption - Standard Deviation - Max and Min Data Readings)

### Description: In the article the authors state that  
# The average hourly electricity consumption is 1.05 kWh. 
# The standard deviation is 0.93. 
# The maximum and minimum data readings are 8.157 kWh and 0 kWh respectively.
# We Want to compute these statistics for our own 15-min interval data and because of that, we must convert the culminative values for energy consumption into the values 
# per interval. Then we will be able to re-group our data into 1-h time resolution and compare that with the article's data set. ###

#Importing Libraries
import pandas as pd

# 1. Load data
file_path = "D:\Research\Article 2 - Dr. Ali Farzi\Data\Heatpump loads\Data supply 1\Heat Profiles\S1_Customer_L_1.csv"
df = pd.read_csv(file_path)

# 2. Parse timestamp and sort (converting timestamp to date-time format)
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp")
df = df.set_index("timestamp")

# 3. Convert culminative energy to interval energy (kWh)
df["energy_15min_kWh"] = df["heat_pump_energy_consumption"].diff()
#Remove first NaN and any negative values (meter resets / errors)
df = df[df["energy_15min_kWh"] >= 0]

# 4. Re-group 15-min data to 1-h data (Sum of 4 intervals = hourly energy)
hourly_energy = df["energy_15min_kWh"].resample("1H").sum()

# 5. Compute descriptive statistics
average_hourly = hourly_energy.mean()
std_hourly = hourly_energy.std()
max_hourly = hourly_energy.max()
min_hourly = hourly_energy.min()

print("Hourly Heat Pump Electricity Consumption Statistics:")
print(f"Average: {average_hourly:.3f} kWh")
print(f"Standard Deviation: {std_hourly:.3f} kWh")
print(f"Maximum: {max_hourly:.3f} kWh")
print(f"Minimum: {min_hourly:.3f} kWh")