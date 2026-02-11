#include <iostream>
#include <string>
#include <vector>

using namespace std;

/*
typedef is command to create alias for data type
typedef vector<string> StringVector;

Alternatively, we can use the 'using' keyword to create alias for data type
using StringVector = vector<string>;
*/

int main(){
    typedef double relanumber_t;
    using relanumber2_t = double;

    relanumber_t a = 10.5;
    relanumber2_t b = 20.5;
    cout << "a = " << a << endl;
    cout << "b = " << b << endl;
    return 0;
}
