#include <iostream>
#include <string>

using namespace std;

/*
While loop syntax:
while(condition){
    //code block to be executed
}
*/

/*
do while loop syntax:
do{
    //code block to be executed
} while(condition);
*/

/*
for loop syntax:
for(initialization; condition; increment/decrement){
    //code block to be executed
}
*/

/*
break and continue statement:
*/

int main(){
    int i = 0;
    // while loop
    while(i < 5){
        cout << "i is: " << i << endl;
        i++;
    }
    // do while loop
    do {
        cout << "i is: " << i << endl;
        i++;
    } while(i < 10);

    // for loop
    for(int j = 0; j < 15; j++){
        cout << "j is: " << j << endl;
    }

    // nested loops
    for(int k = 0; k < 5; k++){
        for(int l = 0; l < 3; l++){
            cout << "k is: " << k << " and l is: " << l << endl;
        }
    }
    
    return 0;
}