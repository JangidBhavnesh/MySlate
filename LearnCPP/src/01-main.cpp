#include <iostream>

using namespace std;

// First C++ program, prints "Hello, World!" to the console

/*
Naming Conventions: Interesting...
Snake Case: file_size
Pascal Case: FileSize
Camel Case: fileSize
Hungarian Notation: iFileSize (where 'i' indicates an integer type)
*/

/*
cout: Standard output stream
cin: Standard input stream
endl: End line, used to insert a new line
*/

int main() {
    int var1 = 10;
    int var2 = 15;
    int temp;
    temp = var1;
    var1 = var2;
    var2 = temp;
    double var3 = 20.5;

    const double PI = 3.14; // Constant variable, cannot be changed

    std::cout << "Hello Bhavnesh!" << std::endl;
    std::cout << "Variable_1:" << var1 << std::endl;
    std::cout << "Variable_2:" << var2 << std::endl;
    std::cout << "Double:" << var3 << std::endl;
    std::cout << "Constant PI:" << PI << std::endl;
    std::cout << "Enter the value of Variable_1: ";
    std::cin >> var1;
    std::cout << "You entered: " << var1 << std::endl;
    return 0;
}