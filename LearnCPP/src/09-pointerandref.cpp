#include <iostream>

using namespace std;
/*
int* n:: pointer to an integer
int& n:: reference to an integer
*/
int main() {
    int n = 10;
    int* ptr = &n; // ptr is a pointer to an integer, pointing to the address of n
    int& ref = n; // ref is a reference to an integer, referring to n

    cout << "Value of n: " << n << endl;
    cout << "Value of *ptr: " << *ptr << endl; // Dereferencing the pointer to get the value of n
    cout << "Value of ref: " << ref << endl; // Using the reference to get the value of n
    
    // memory address
    cout << "Address of n: " << &n << endl; // Address of n
    cout << "Value of ptr: " << ptr << endl; // Value of ptr, which is the address of n
    cout << "Address of ref: " << &ref << endl; // Address of ref
    return 0;
}