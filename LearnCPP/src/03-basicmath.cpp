#include <iostream>
#include <cmath> // Include cmath for mathematical functions

/*
There a ton of funtions in the cmath library.
Here are some commonly used ones:
1. sqrt(x): Returns the square root of x.
2. pow(x, y): Returns x raised to the power of y.
3. abs(x): Returns the absolute value of x.
4. ceil(x): Returns the smallest integer greater than or equal to x.
5. floor(x): Returns the largest integer less than or equal to x.
6. round(x): Rounds x to the nearest integer.
7. sin(x), cos(x), tan(x): Trigonometric functions (x in radians).
8. log(x): Returns the natural logarithm (base e) of x.
9. exp(x): Returns e raised to the power of x.
10. fmod(x, y): Returns the remainder of x divided by y.
*/

/*
Initialzation of variable with safety
double var1{}; // Initializes var1 to 0.0
int var2{};    // Initializes var2 to 0
char var3{};   // Initializes var3 to '\0'
bool var4{};   // Initializes var4 to false
*/
using namespace std;

int main() {
    double num1, num2;
    num1 = 9.76;
    num2 = floor(num1); // Using floor function from cmath
    cout << "Number: " << num1 << endl;
        cout << "Floor value: " << num2 << endl;

    // Area of a circle calculation
    const double PI = 3.14159;
    cout << "Enter the radius of the circle: ";
    double radius;
    cin >> radius;
    double area = PI * pow(radius, 2); // Using pow function from cmath
    cout << "Area of the circle: " << area << endl;
    return 0;
}