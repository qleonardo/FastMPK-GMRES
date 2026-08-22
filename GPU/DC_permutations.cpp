#include <iostream>
#include <assert.h>
#include <algorithm>
#include "DC.h"

using namespace std;

void DC_permute(int **tab, int *ntab, int *val, int *rev, int *perm, int localNbRow, int firstRow)
{
    int **new_tab = new int*[localNbRow];
    int *new_ntab = new int[localNbRow];
    int *new_val = new int[localNbRow];
    int *new_rev = new int[localNbRow];
    
    #pragma omp parallel for
    for (int i = 0; i < localNbRow; i++) {
        int dst = perm[i] + firstRow;
        new_tab[i] = tab[dst];
        new_ntab[i] = ntab[dst];
        new_val[i] = val[dst]; 
        new_rev[i] = rev[dst]; 
    }
    
    #pragma omp parallel for
    for (int i = 0; i < localNbRow; i++) {
        int dst = i+firstRow;
        tab[dst] = new_tab[i];
        ntab[dst] = new_ntab[i];
        val[dst] = new_val[i]; 
        rev[dst] = new_rev[i]; 
    }

    delete[] new_ntab, delete[] new_tab, delete[] new_val, delete[] new_rev;
}

// Create permutation array from partition array
void DC_create_permutation (int *perm, int *part, int size)
{
    pair<int,int> *a;
    a = new pair<int,int>[size];
    
#ifdef FORKJOIN
    #pragma omp parallel for
#endif
    for (int i = 0; i < size; i++)
        a[i] = make_pair(part[i], i);

    sort(a, a+size);

#ifdef FORKJOIN
    #pragma omp parallel for
#endif
    for (int i = 0; i < size; i++)
        perm[i] = a[i].second;
    
    delete[] a;
}