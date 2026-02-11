#include <iostream>

using namespace std;

/*
Conditional operators like if and else
if (condition) {
    // code to execute if condition is true
} 
else if (another condition) {
    // code to execute if another condition is true
}
else {
    // code to execute if condition is false
}
*/

/*
switch is used to execute one block of code from multiple alternatives:
probably more efficient than if-else for multiple conditions and for sure
better readability for multiple conditions.
TODO: Chekc python equivalent of switch.
switch (expression) {
    case constant1:
        // code to execute if expression equals constant1
        break;
    case constant2:
        // code to execute if expression equals constant2
        break;
    ...
    default:
        // code to execute if expression does not match any case
        break;
}
*/

/*
ternary operator is a shorthand for an if-else statement.
It's useful for simple conditional assignments.
result = (condition) ? value_if_true : value_if_false;
*/

int main() {
    int age;
    int monthno;

    // If-else statement
    cout << "Enter your age: ";
    cin >> age;
    if (age <= 15){
        cout << "You are a child." << endl;
    }
    else if (age > 15 && age <= 20) {
        cout << "You are a teenager." << endl;
    }
    else if (age > 20 && age <= 80) {
        cout << "You are an adult old man." << endl;
    }
    else {
        cout << "Why are you still alive?" << endl;
    }

    // Ternary operator
    string name = (age > 18) ? "Adult" : "Minor";
    cout << "Using ternary operator: " << endl;
    cout << "You are a " << name << "." << endl;

    cout << "Enter the month number: ";
    cin >> monthno;
    if (monthno == 1) {
        cout << "January" << endl;
    }
    else if (monthno == 2) {
        cout << "February" << endl;
    }
    else if (monthno == 3) {
        cout << "March" << endl;
    }
    else if (monthno == 4) {
        cout << "April" << endl;
    }
    else if (monthno == 5) {
        cout << "May" << endl;
    }
    else if (monthno == 6) {
        cout << "June" << endl;
    }
    else if (monthno == 7) {
        cout << "July" << endl;
    }
    else if (monthno == 8) {
        cout << "August" << endl;
    }
    else if (monthno == 9) {
        cout << "September" << endl;
    }
    else if (monthno == 10) {
        cout << "October" << endl;
    }
    else if (monthno == 11) {
        cout << "November" << endl;
    }
    else if (monthno == 12) {
        cout << "December" << endl;
    }
    else {
        cout << "Invalid month number" << endl;
    }

    // Switch statement
    switch(monthno) {
        case 1:
            cout << "January" << endl;
            break;
        case 2:
            cout << "February" << endl;
            break;
        case 3:
            cout << "March" << endl;
            break;
        case 4:
            cout << "April" << endl;
            break;
        case 5:
            cout << "May" << endl;
            break;
        case 6:
            cout << "June" << endl;
            break;
        case 7:
            cout << "July" << endl;
            break;
        case 8:
            cout << "August" << endl;
            break;
        case 9:
            cout << "September" << endl;
            break;
        case 10:
            cout << "October" << endl;
            break;
        case 11:
            cout << "November" << endl;
            break;
        case 12:
            cout << "December" << endl;
            break;
        default:
            cout << "Invalid month number" << endl;
            break;
    }
    return 0;
}