#include <iostream>
#include <string>

using namespace std;
/*
Functions in C++

void name(parameters){
    // function body
}

In case of a function with a return value:
return_type name(parameters){
    // function body
    return value;
}
*/

// Basic function
void wishHappyBirthday(string name) {
    cout << "Happy Birthday!" << name << "\n" << endl;
}

// Function with a return value
double areaofcircle(double rad){
    double area = 3.14 * rad * rad;
    return area;
}

// string based function
string greet(string name){
    return "Hello, " + name + "!";
}

int main() {
    // Function call
    string name = "Alice";
    for (int i =0; i < 5; i++) {
        wishHappyBirthday(name);
    }
    // Function with return value
    double rad;
    cout << "Enter the radius of the circle: ";
    cin >> rad;
    double area = areaofcircle(rad);
    cout << "The area of the circle is: " << area << endl;
    
    // String based function
    string greeting = greet(name);
    cout << greeting << endl;
    return 0;

}

