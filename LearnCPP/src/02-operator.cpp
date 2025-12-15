#include <iostream>

using namespace std;

/*
Basic Operators in C++

Addition +
Subtraction -
Multiplication *
Division /
Modulus % (for integers)
Increment ++
Decrement --
Assignment =
Compound Assignment (+=, -=, *=, /=, %=)
Comparison (==, !=, >, <, >=, <=)
Logical (&&, ||, !)
*/

/*
Data Types:
int: Integer type
    short: Short integer type
    long: Long integer type
float: Floating point type
double: Double precision floating point type
char: Character type
bool: Boolean type (true/false)
*/

/*
Number Systems:
Decimal numbers (0-9)
Hexadecimal numbers: (0-9, A-F) Prefix with 0x or 0X (e.g., 0x1A3F)
Binary numbers: Prefix with 0b or 0B (e.g., 0b1010)
*/

int main() {
    int var1 = 10;
    int var2 = 15;
    int var3 = var1++;
    int var4 = ++var2;

    cout << "Variable_1:" << var1 << endl;
    cout << "Variable_2:" << var2 << endl;
    cout << "Variable_3:" << var3 << endl;
    cout << "Variable_4:" << var4 << endl;
    return 0;
}

