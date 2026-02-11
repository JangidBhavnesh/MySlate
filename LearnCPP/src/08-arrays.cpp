#include <iostream>
#include <string>

/*
Arrays:
arryname[size] = {value1, value2, ..., valueN};
- Characteristics:
    - They contain a collection of elements of the same data type
    - fixed size
    - elements are stored in contiguous memory locations
    - access elements using index
    - can be of any data type
    - can be multi-dimensional (e.g., 2D arrays)
    - can be initialized at the time of declaration
    - can be passed to functions as arguments
    - can be returned from functions
    - can be dynamically allocated and deallocated
*/

/*
- `sizeof(array)` returns the total size of the array in bytes.
Number of elements in an array can be calculated using `sizeof(array) / sizeof(array[0])`.
*/

/*
Filling an array with values:
fill(array.begin(), array.end(), value);
*/
using namespace std;

double sumArray(double arr[]) {
    double sum = 0;
    int size = sizeof(arr) / sizeof(arr[0]);
    for (int i = 0; i < size; i++) {
        sum += arr[i];
    }
    return sum;
}

int main() {
    
    // Declare and initialize an array of integers
    string fruits[] = {"Apple", "Banana", "Cherry"};
    cout << fruits[0] << endl;
    cout << fruits[1] << endl;
    cout << fruits[2] << endl;

    // Accessing elements using a loop and total size of the array
    double numbers[5] = {1.1, 2.2, 3.3, 4.4, 5.5};
    cout << "Size of the numbers array: " << sizeof(numbers) << " bytes";
    cout << "Number of elements in the numbers array: " << sizeof(numbers) / sizeof(numbers[0]) << endl;

    // Accessing elements using a loop
    for (int i = 0; i < sizeof(numbers) / sizeof(numbers[0]); i++) {
        cout << numbers[i] << endl;
    }

    // Function to calculate the sum of elements in an array
    double result = sumArray(numbers);
    cout << "Sum of elements in the numbers array: " << result << endl;
    
    //filling an array with values
    string colors[100];
    fill(colors, colors + 100, "Red");
    for (int i = 0; i < 100; i+=10) {
        colors[i] = "Blue";
    }

    // 2D array
    string matrix[3][3] = {{"A", "B", "C"}, {"D", "E", "F"}, {"G", "H", "I"}};

    // print the rows and columns of the matrix
    int rows = sizeof(matrix) / sizeof(matrix[0]);
    int cols = sizeof(matrix[0]) / sizeof(matrix[0][0]);
    cout << "Number of rows in the matrix: " << rows << endl;
    cout << "Number of columns in the matrix: " << cols << endl;

    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            cout << matrix[i][j] << " ";
        }
        cout << endl;
    }

    // 3D array
    return 0;
}