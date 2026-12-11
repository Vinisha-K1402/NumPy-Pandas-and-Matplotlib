
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Marks of 4 students in 3 subjects
marks = np.array([
    [80, 75, 90],
    [65, 70, 85],
    [90, 88, 95],
    [55, 60, 70]
])

print("Original Marks:")
print(marks)

# Shape
print("\nShape:", marks.shape)

# Student averages (axis=1)
student_avg = np.mean(marks, axis=1)
print("\nStudent Averages:", student_avg)

# Subject averages (axis=0)
subject_avg = np.mean(marks, axis=0)
print("\nSubject Averages:", subject_avg)

# Add 5 grace marks using broadcasting
grace_marks = marks + 5
print("\nMarks after Grace Marks:")
print(grace_marks)

# Weighted scores using np.dot
weights = np.array([0.4, 0.35, 0.25])

weighted_scores = np.dot(grace_marks, weights)

print("\nWeighted Scores:", weighted_scores)


# Load employee data
df = pd.read_csv("data/employees_dirty.csv")

print("\nOriginal Employee Data:")
print(df)

# Display information
print("\nData Information:")
df.info()

# Statistical summary
print("\nStatistical Description:")
print(df.describe())

# Using loc
print("\nUsing loc:")
print(df.loc[0:2, ["name", "department", "salary"]])

# Using iloc
print("\nUsing iloc:")
print(df.iloc[0:3, 0:4])

# Filtering
print("\nIT Department Employees:")
print(df[df["department"] == "IT"])

# Salary greater than 50000
print("\nSalary Above 50000:")
print(df[df["salary"] > 50000])



#  DATA CLEANING

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:", df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Convert salary to numeric type
df["salary"] = pd.to_numeric(
    df["salary"],
    errors="coerce"
)

# Fill missing salaries with median
median_salary = df["salary"].median()

df["salary"] = df["salary"].fillna(median_salary)

# Correct data types
df["id"] = df["id"].astype(int)
df["salary"] = df["salary"].astype(int)

print("\nCleaned Employee Data:")
print(df)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nDuplicate Rows After Cleaning:")
print(df.duplicated().sum())

print("\nMedian Salary Used:", median_salary)


#  GROUPBY AGGREGATION

department_summary = df.groupby("department").agg(
    headcount=("id", "count"),
    average_salary=("salary", "mean"),
    maximum_salary=("salary", "max")
)

print("\nDepartment Summary:")
print(department_summary)


# MERGING DATASETS

# Load departments data
departments = pd.read_csv("data/departments.csv")

# Inner join
inner_merge = pd.merge(
    df,
    departments,
    on="department",
    how="inner"
)

print("\nINNER JOIN:")
print(inner_merge)

# Left join
left_merge = pd.merge(
    departments,
    df,
    on="department",
    how="left"
)

print("\nLEFT JOIN:")
print(left_merge)

# Outer join
outer_merge = pd.merge(
    df,
    departments,
    on="department",
    how="outer",
    indicator=True
)

print("\nOUTER JOIN:")
print(outer_merge)

# Department without employees
no_employees = outer_merge[
    outer_merge["_merge"] == "right_only"
]

print("\nDepartments Without Employees:")
print(no_employees[["department", "head", "budget"]])

# TASK 3 - PART 6: MATPLOTLIB CHARTS

# Calculate department average salary
avg_salary = df.groupby("department")["salary"].mean()

# 1. BAR CHART
plt.figure(figsize=(8, 5))

avg_salary.plot(
    kind="bar",
    label="Average Salary"
)

plt.title("Average Salary by Department")
plt.xlabel("Department")
plt.ylabel("Average Salary")
plt.legend()
plt.tight_layout()

plt.savefig("reports/bar_chart.png")
plt.show()

print("Insight: IT has the highest average salary among the departments.")

# 2. HISTOGRAM
plt.figure(figsize=(8, 5))

plt.hist(
    df["salary"],
    bins=5,
    label="Employee Salary"
)

plt.title("Employee Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Number of Employees")
plt.legend()
plt.tight_layout()

plt.savefig("reports/histogram.png")
plt.show()

print("Insight: The histogram shows the distribution of employee salaries.")

# 3. SCATTER PLOT
plt.figure(figsize=(8, 5))

plt.scatter(
    df["id"],
    df["salary"],
    label="Employee Salary"
)

plt.title("Employee ID vs Salary")
plt.xlabel("Employee ID")
plt.ylabel("Salary")
plt.legend()
plt.tight_layout()

plt.savefig("reports/scatter_chart.png")
plt.show()

print("Insight: The scatter plot shows salary differences across employees.")

# 4. LINE CHART
plt.figure(figsize=(8, 5))

avg_salary.plot(
    kind="line",
    marker="o",
    label="Average Salary"
)

plt.title("Average Salary Trend by Department")
plt.xlabel("Department")
plt.ylabel("Average Salary")
plt.legend()
plt.tight_layout()

plt.savefig("reports/line_chart.png")
plt.show()

print("Insight: The line chart compares average salaries across departments.")

print("\nAll 4 charts saved successfully!")
