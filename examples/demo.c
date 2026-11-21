/* Compile with: gcc -O1 -c demo.c -o demo.o */
int mystery_fn(int a, int b) {
    int temp = a > b ? a : b;
    return temp;
}
