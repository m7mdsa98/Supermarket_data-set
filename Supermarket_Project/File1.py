#This project made by:

#Mohammad Majed Sarsour     202320648   (class 2)
#Saif Alden Ibrahim Qasas   202310081   (class 2)
#Mohammad Waleen Assaf      202320619   (class 4)


import sys
sys.stdin = open("input.txt", "r")
sys.stdout = open("output.txt", "w")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns



#---------------------------------
# 
# 
# LINK OF PRESENTATION:
# https://drive.google.com/file/d/1nEGPdoAeveDH_t1JkIZufziypxkeszHN/view?usp=sharing
# 
# 
#---------------------------------




# ----------------------
# 1. Load & Inspect Data
# ----------------------
df = pd.read_csv('supermarket_sales.csv')

# print first 2 rows
print('===========Rows===========')
print(df.head(2))

#print the info for this dataset
print('===========Info===========')
print(df.info())

#print the describe
print('===========describe===========')
print(df.describe())
    



# ----------------------
# 2. Data Cleaning
# ----------------------


# Counting the missing values
print('===========Missing Values===========')
print(df.isnull().sum())

#Clean all NULL values(if there's any)
df.dropna(inplace = True)

print(df.dtypes)




# ----------------------
# 3. Exploratory Analysis
# ----------------------

# compute the data
Categories = ['Branch', 'Customer type', 'Gender', 'Payment']

for i in Categories:
    print(f'The statistics for {i} is:')
    stats = df.groupby(i)['Sales'].agg(['mean', 'median', 'max', 'min'])
    print(stats)

plt.figure(figsize=(8, 4))
sns.histplot(df['Sales'], kde=True, color='black')
plt.title('Distribution of Sales')
plt.show()

for i in Categories:
    plt.figure(figsize=(8, 4))
    sns.countplot(data=df, x=i, palette=['blue', 'green', 'red'])
    plt.title(f'Frequency of {i}')
    plt.show()

# ----------------------
# 4. Sales and Revenue Analysis
# ----------------------


# visualizations for the Sales & Revenue
plt.figure(figsize=(10, 8))
numeric_cols = df.select_dtypes(include=['float64', 'int64'])
sns.heatmap(numeric_cols.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()



plt.figure(figsize=(12, 6))
sns.boxplot(data=df, x='Product line', y='gross income', palette=['blue', 'green', 'red'])
plt.xticks(rotation=45)
plt.title('Gross Income')
plt.show()



# # ----------------------
# # 5. Visualization
# # ----------------------

# #  This is the Visualizations



# Sales Trend Over Time
daily_sales = df.groupby('Date')['Sales'].sum().reset_index()
plt.figure(figsize=(12, 5))
sns.lineplot(data=daily_sales, x='Date', y='Sales', marker='o', color='green')
plt.title('Sales Trend Over Time')
plt.xticks(rotation=45)
plt.show()


# Rating Trend Over Time
daily_rating = df.groupby('Date')['Rating'].mean().reset_index()
plt.figure(figsize=(12, 5))
sns.lineplot(data=daily_rating, x='Date', y='Rating', marker='s', color='blue')
plt.title('Rating Trend Over Time')
plt.xticks(rotation=45)
plt.show()

# Relationship: Sales vs. Rating
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='Rating', y='Sales', hue='Branch', alpha=0.7)
plt.title('Scatter Plot: Sales vs. Rating')
plt.show()

# ----------------------
# 6. Advanced Questions
# ----------------------

branch_rev = df.groupby('Branch')['Sales'].sum()

print(f"\nQ1: Highest Revenue Branch: {branch_rev.idxmax()}")

print(f"Q2: Average Spend per Customer Type:\n{df.groupby('Customer type')['Sales'].mean()}")

print(f"Q3: Most Used Payment Method: {df['Payment'].value_counts().idxmax()}")

print(f"Q4: Highest Rated Product Line: {df.groupby('Product line')['Rating'].mean().idxmax()}")

corr_val = df['Unit price'].corr(df['Quantity'])

print(f"Q5: Correlation between Price and Quantity: {corr_val:.4f}")
print("Result: Since the value is close to zero, there is no significant relationship.")