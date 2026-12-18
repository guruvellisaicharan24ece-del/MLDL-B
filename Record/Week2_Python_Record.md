# Machine Learning and Deep Learning Laboratory — Record

**Course Code:** 23EC9203  
**Department:** Electronics and Communication Engineering  
**Week:** 2  
**Topic:** NumPy for Scientific Computing in Python  
**Name:** _[Your Name]_  
**Roll No:** _[Your Roll No]_  
**Date:** _[Date]_

---

## AIM

To study the NumPy library in Python and to write Python programs for creating one-dimensional and two-dimensional arrays, exploring array attributes, indexing and slicing, performing arithmetic and statistical operations, reshaping and transposing arrays, matrix multiplication, and engineering applications using sensor data.

---

## THEORY

### What is NumPy?

NumPy (Numerical Python) is a fundamental library for scientific computing in Python. It provides a high-performance multidimensional array object called `ndarray` and a collection of mathematical functions to operate on these arrays.

Unlike Python lists, NumPy arrays store all elements of the same data type and support vectorized operations, which means operations are applied to the entire array at once without using loops. This makes NumPy much faster for numerical and data-analysis tasks.

### Key Concepts Covered in This Week

1. **Importing NumPy and checking its version** — `import numpy as np` and `np.__version__`.
2. **Creating arrays** — `np.array()`, `np.zeros()`, `np.ones()`, `np.arange()`, `np.linspace()`.
3. **Array attributes** — `ndim` (number of dimensions), `shape` (size of each dimension), `size` (total elements), `dtype` (data type).
4. **Indexing** — accessing individual elements using `arr[index]` for 1D and `arr[row, col]` for 2D arrays.
5. **Slicing** — extracting a range of elements using `arr[start:stop:step]`.
6. **Arithmetic operations** — element-wise addition, subtraction, multiplication, division between arrays and scalar operations.
7. **Statistical functions** — `np.sum()`, `np.mean()`, `np.max()`, `np.min()`, `np.median()`.
8. **Axis parameter** — `axis=0` for column-wise and `axis=1` for row-wise calculations.
9. **Reshaping** — `arr.reshape(rows, cols)` to change the shape of an array.
10. **Transpose** — `arr.T` to swap rows and columns.
11. **Filtering / Comparison** — boolean indexing to select elements satisfying a condition.
12. **Matrix multiplication** — `A @ B` or `np.dot(A, B)`.

### Why NumPy is Important for ML / ECE

Machine learning algorithms work on numerical data stored in matrices and vectors. NumPy forms the foundation of libraries such as Pandas, Matplotlib, and Scikit-learn. In Electronics and Communication Engineering, sensor readings (temperature, voltage, vibration) are naturally stored and analyzed using NumPy arrays.

---

## PROGRAMS

### PROGRAM-1: Import NumPy and Display Its Version

**Problem Statement:** Import NumPy, compare a Python list operation with a NumPy array operation, and display the NumPy version.

```python
import numpy as np

temperature = [25, 28, 30, 32, 35]
print(temperature)

result = [x * 2 for x in temperature]
print(result)

temperature = np.array([25, 28, 30, 32, 35])
result = temperature * 2
print(result)

print("NumPy imported successfully")
print("NumPy Version:", np.__version__)
print(np.array(temperature))
```

**Output:**
```
[25, 28, 30, 32, 35]
[50, 56, 60, 64, 70]
[50 56 60 64 70]
NumPy imported successfully
NumPy Version: 2.4.6
array([25, 28, 30, 32, 35])
```

---

### PROGRAM-2: Creating a One-Dimensional Array

**Problem Statement:** Create a 1D array using `np.array()`, `np.zeros()`, `np.ones()`, `np.arange()`, and `np.linspace()`.

```python
import numpy as np

numbers = np.array([10, 20, 30, 40, 50])
print("Array:", numbers)

arr = np.zeros(5)
print(arr)

arr = np.ones(5)
print(arr)

result = np.arange(0, 10, 2)
print(result)

arr = np.arange(1, 11, 2)
print(arr)

arr = np.linspace(0, 10, 5)
print(arr)
```

**Output:**
```
Array: [10 20 30 40 50]
[0. 0. 0. 0. 0.]
[1. 1. 1. 1. 1.]
[0 2 4 6 8]
[1 3 5 7 9]
[ 0.   2.5  5.   7.5 10. ]
```

---

### PROGRAM-3: Exploring Array Attributes

**Problem Statement:** Create a 2D array and display its number of dimensions, shape, total elements, and data type.

```python
import numpy as np

# Defining a 2D NumPy array properly using a nested list
arr_2d = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print("Array:\n", arr_2d)
print("Number of Dimensions:", arr_2d.ndim)
print("Shape:", arr_2d.shape)
print("Total Elements:", arr_2d.size)
print("Data Type:", arr_2d.dtype)
```

**Output:**
```
Array:
 [[10 20 30]
 [40 50 60]]
Number of Dimensions: 2
Shape: (2, 3)
Total Elements: 6
Data Type: int64
```

---

### PROGRAM-4: Creating a Two-Dimensional Array

**Problem Statement:** Create a 2D array using `np.array()`, `np.zeros()`, and `np.ones()` and display its dimensions, shape, and size.

```python
import numpy as np

arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])
print(arr)

print("Dimensions:", arr.ndim)
print("Shape:", arr.shape)
print("Total Elements:", arr.size)

arr = np.zeros((2, 3))
print(arr)

arr = np.ones((3, 2))
print(arr)
```

**Output:**
```
[[10 20 30]
 [40 50 60]]
Dimensions: 2
Shape: (2, 3)
Total Elements: 6
[[0. 0. 0.]
 [0. 0. 0.]]
[[1. 1.]
 [1. 1.]
 [1. 1.]]
```

---

### PROGRAM-5: Accessing Elements in a 1D Array

**Problem Statement:** Access the first, third, and last elements of a 1D array using indexing.

```python
import numpy as np

arr = np.array([10, 20, 30, 40, 50])

print("First Element:", arr[0])
print("Third Element:", arr[2])
print("Last Element:", arr[-1])
```

**Output:**
```
First Element: 10
Third Element: 30
Last Element: 50
```

---

### PROGRAM-6: Accessing Elements in a 2D Array

**Problem Statement:** Access specific elements of a 2D array using row and column indices.

```python
import numpy as np

arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print("First Row, First Column:", arr[0, 0])
print("First Row, Third Column:", arr[0, 2])
print("Second Row, Second Column:", arr[1, 1])
print("Last Element:", arr[-1, -1])
```

**Output:**
```
First Row, First Column: 10
First Row, Third Column: 30
Second Row, Second Column: 50
Last Element: 60
```

---

### PROGRAM-7: Slicing a 1D Array

**Problem Statement:** Slice a 1D array to get the first three elements, elements from index 2, first four elements, and every second element.

```python
import numpy as np

arr = np.array([10, 20, 30, 40, 50, 60])

print("First Three Elements:", arr[0:3])
print("Elements from Index 2:", arr[2:])
print("First Four Elements:", arr[:4])
print("Every Second Element:", arr[::2])
```

**Output:**
```
First Three Elements: [10 20 30]
Elements from Index 2: [30 40 50 60]
First Four Elements: [10 20 30 40]
Every Second Element: [10 30 50]
```

---

### PROGRAM-8: Slicing a 2D Array

**Problem Statement:** Slice a 2D array to get the first row, second column, and first two rows and columns.

```python
import numpy as np

arr = np.array([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

print("First Row:")
print(arr[0, :])

print("Second Column:")
print(arr[:, 1])

print("First Two Rows and First Two Columns:")
print(arr[0:2, 0:2])
```

**Output:**
```
First Row:
[10 20 30]
Second Column:
[20 50 80]
First Two Rows and First Two Columns:
[[10 20]
 [40 50]]
```

---

### PROGRAM-9: Arithmetic Operations on 1D Arrays

**Problem Statement:** Perform element-wise addition, subtraction, multiplication, and division on two 1D arrays.

```python
import numpy as np

a = np.array([10, 20, 30])
b = np.array([1, 2, 3])

print("Array A:", a)
print("Array B:", b)

print("Addition:", a + b)
print("Subtraction:", a - b)
print("Multiplication:", a * b)
print("Division:", a / b)
```

**Output:**
```
Array A: [10 20 30]
Array B: [1 2 3]
Addition: [11 22 33]
Subtraction: [ 9 18 27]
Multiplication: [10 40 90]
Division: [10. 10. 10.]
```

---

### PROGRAM-10: Scalar Operations

**Problem Statement:** Perform arithmetic operations between an array and a single value (scalar).

```python
import numpy as np

arr = np.array([10, 20, 30, 40])

print("Original Array:", arr)

print("Addition:", arr + 5)
print("Subtraction:", arr - 5)
print("Multiplication:", arr * 2)
print("Division:", arr / 2)
```

**Output:**
```
Original Array: [10 20 30 40]
Addition: [15 25 35 45]
Subtraction: [ 5 15 25 35]
Multiplication: [20 40 60 80]
Division: [ 5. 10. 15. 20.]
```

---

### PROGRAM-11: Statistical Operations on a 1D Array

**Problem Statement:** Calculate the sum, average, maximum, minimum, and median of student marks stored in a 1D array.

```python
import numpy as np

marks = np.array([75, 80, 85, 90, 95])

print("Marks:", marks)

print("Total Marks:", np.sum(marks))
print("Average Marks:", np.mean(marks))
print("Maximum Marks:", np.max(marks))
print("Minimum Marks:", np.min(marks))
print("Median Marks:", np.median(marks))
```

**Output:**
```
Marks: [75 80 85 90 95]
Total Marks: 425
Average Marks: 85.0
Maximum Marks: 95
Minimum Marks: 75
Median Marks: 85.0
```

---

### PROGRAM-12: Row-wise and Column-wise Calculations (Axis Parameter)

**Problem Statement:** Demonstrate the `axis` parameter by calculating total, column-wise, and row-wise sums and averages of a 2D array.

```python
import numpy as np

arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print("Original Array:")
print(arr)

print("Total Sum:", np.sum(arr))

print("Column-wise Sum:")
print(np.sum(arr, axis=0))

print("Row-wise Sum:")
print(np.sum(arr, axis=1))

print("Column-wise Average:")
print(np.mean(arr, axis=0))

print("Row-wise Average:")
print(np.mean(arr, axis=1))
```

**Output:**
```
Original Array:
[[10 20 30]
 [40 50 60]]
Total Sum: 210
Column-wise Sum:
[50 70 90]
Row-wise Sum:
[ 60 150]
Column-wise Average:
[25. 35. 45.]
Row-wise Average:
[20. 50.]
```

---

### PROGRAM-13: Reshaping a 1D Array into a 2D Array

**Problem Statement:** Reshape a 1D array into a 2D array using `reshape()`.

```python
import numpy as np

arr = np.array([10, 20, 30, 40, 50, 60])

new_arr = arr.reshape(2, 3)

print("Original Array:")
print(arr)

print("Reshaped Array:")
print(new_arr)

arr = np.array([1, 2, 3, 4, 5, 6])
print(arr.reshape(3, 2))
```

**Output:**
```
Original Array:
[10 20 30 40 50 60]
Reshaped Array:
[[10 20 30]
 [40 50 60]]
[[1 2]
 [3 4]
 [5 6]]
```

---

### PROGRAM-14: Transpose of a Matrix

**Problem Statement:** Find the transpose of a 2D array using the `.T` attribute.

```python
import numpy as np

arr = np.array([
    [10, 20, 30],
    [40, 50, 60]
])

print("Original Array:")
print(arr)

print("Transpose:")
print(arr.T)
```

**Output:**
```
Original Array:
[[10 20 30]
 [40 50 60]]
Transpose:
[[10 40]
 [20 50]
 [30 60]]
```

---

### PROGRAM-15: Analysis of Temperature Sensor Readings

**Problem Statement:** A temperature sensor attached to an electrical motor records the following readings: 28, 30, 32, 29, 35, 31, 33. Calculate the average, maximum, minimum, and range of temperature.

```python
import numpy as np

temperature = np.array([28, 30, 32, 29, 35, 31, 33])

print("Temperature Readings:", temperature)

average = np.mean(temperature)
maximum = np.max(temperature)
minimum = np.min(temperature)
temperature_range = maximum - minimum

print("Average Temperature:", average)
print("Maximum Temperature:", maximum)
print("Minimum Temperature:", minimum)
print("Temperature Range:", temperature_range)
```

**Output:**
```
Temperature Readings: [28 30 32 29 35 31 33]
Average Temperature: 31.142857142857142
Maximum Temperature: 35
Minimum Temperature: 28
Temperature Range: 7
```

---

### PROGRAM-16: Analysis of Multiple Sensor Measurements Using a 2D Array

**Problem Statement:** A motor monitoring system records temperature and vibration measurements at four different time intervals. Create a 2D array and calculate the average temperature and average vibration.

| Observation | Temperature (°C) | Vibration |
|-------------|------------------|-----------|
| 1 | 28.5 | 2.1 |
| 2 | 30.0 | 2.5 |
| 3 | 32.5 | 3.0 |
| 4 | 35.0 | 4.2 |

```python
import numpy as np

sensor_data = np.array([
    [28.5, 2.1],
    [30.0, 2.5],
    [32.5, 3.0],
    [35.0, 4.2]
])

print("Sensor Data:")
print(sensor_data)

print("Shape:", sensor_data.shape)

average_values = np.mean(sensor_data, axis=0)

print("Average Temperature:", average_values[0])
print("Average Vibration:", average_values[1])
```

**Output:**
```
Sensor Data:
[[28.5  2.1]
 [30.   2.5]
 [32.5  3. ]
 [35.   4.2]]
Shape: (4, 2)
Average Temperature: 31.5
Average Vibration: 2.95
```

---

### PROGRAM-17: Array Comparison and Filtering

**Problem Statement:** Identify temperature readings above 30 °C from the sensor data using boolean indexing.

```python
import numpy as np

sensor_data = np.array([
    [28.5, 2.1],
    [30.0, 2.5],
    [32.5, 3.0],
    [35.0, 4.2]
])

temperature = sensor_data[:, 0]
print("Temperature Readings:", temperature)

high_temp = temperature[temperature > 30]
print("Temperature Readings Above 30°C:", high_temp)

print("Number of High Temperature Readings:", high_temp.size)
```

**Output:**
```
Temperature Readings: [28.5 30.  32.5 35. ]
Temperature Readings Above 30°C: [32.5 35. ]
Number of High Temperature Readings: 2
```

---

### PROGRAM-18: Matrix Multiplication

**Problem Statement:** Perform matrix multiplication of two 2×2 matrices using the `@` operator.

```python
import numpy as np

A = np.array([
    [1, 2],
    [3, 4]
])

B = np.array([
    [5, 6],
    [7, 8]
])

result = A @ B

print("Matrix A:")
print(A)

print("Matrix B:")
print(B)

print("Matrix Multiplication:")
print(result)
```

**Output:**
```
Matrix A:
[[1 2]
 [3 4]]
Matrix B:
[[5 6]
 [7 8]]
Matrix Multiplication:
[[19 22]
 [43 50]]
```

---

## RESULT

All the above programs were executed successfully. One-dimensional and two-dimensional NumPy arrays were created using `array()`, `zeros()`, `ones()`, `arange()`, and `linspace()`. Array attributes (`ndim`, `shape`, `size`, `dtype`) were verified. Indexing and slicing were used to access and extract elements. Element-wise and scalar arithmetic operations, statistical functions, the `axis` parameter, reshaping, transposition, filtering, and matrix multiplication were demonstrated. Engineering applications on motor temperature and vibration sensor data were also performed successfully.

---

## VIVA QUESTIONS

**Q1. What is NumPy?**  
Ans: NumPy is a Python library for scientific computing that provides a fast multidimensional array object (`ndarray`) and mathematical functions to operate on arrays.

**Q2. What is the difference between a Python list and a NumPy array?**  
Ans: A Python list can hold elements of different types and operations need loops, whereas a NumPy array holds elements of the same type and supports vectorized operations on the whole array at once, making it faster.

**Q3. What are the important attributes of a NumPy array?**  
Ans: `ndim` (number of dimensions), `shape` (size of each dimension), `size` (total number of elements), and `dtype` (data type of elements).

**Q4. What is the difference between `np.arange()` and `np.linspace()`?**  
Ans: `np.arange(start, stop, step)` returns evenly spaced values within a given interval using a step size. `np.linspace(start, stop, num)` returns `num` evenly spaced values between start and stop.

**Q5. What is indexing and slicing?**  
Ans: Indexing accesses a single element using its position, e.g., `arr[0]`. Slicing extracts a range of elements using `arr[start:stop:step]`.

**Q6. What does the `axis` parameter do?**  
Ans: `axis=0` performs the operation column-wise (along rows), and `axis=1` performs it row-wise (along columns). Without `axis`, the operation is applied to the entire array.

**Q7. What is the difference between `reshape()` and `transpose()`?**  
Ans: `reshape(rows, cols)` changes the shape of an array without changing its data. `transpose()` (`.T`) swaps the rows and columns of a 2D array.

**Q8. How is matrix multiplication performed in NumPy?**  
Ans: Using the `@` operator or `np.dot()`, e.g., `result = A @ B`. The number of columns of A must equal the number of rows of B.

**Q9. What is boolean indexing / filtering?**  
Ans: It selects elements satisfying a condition, e.g., `temperature[temperature > 30]` returns only temperatures above 30 °C.

**Q10. Why is NumPy important in Machine Learning?**  
Ans: ML algorithms operate on numerical matrices and vectors. NumPy provides efficient storage and computation of such data and is the base for libraries like Pandas, Matplotlib, and Scikit-learn.

---

## OBSERVATIONS / REMARKS

- NumPy arrays are more efficient than Python lists for numerical computations.
- All elements in a NumPy array have the same data type (`dtype`).
- Vectorized operations avoid explicit loops and improve performance.
- The `axis` parameter is useful for row-wise and column-wise analysis of sensor data.
- Sensor data analysis using NumPy is directly applicable to real-time motor monitoring systems in ECE.

---

*Record prepared based on Observation/Week2_Python.ipynb — Week 2: NumPy for Scientific Computing in Python.*
