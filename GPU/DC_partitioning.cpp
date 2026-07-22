#include <cstring>
#include <iostream>
#include <cmath>
#include <assert.h>
#include <omp.h>
#include <algorithm>
#include <queue>
#include <vector>
#ifdef CILK
    #include <cilk/cilk.h>
#endif
#include <pthread.h>

#include "DC.h"


// Create local RowToNode array containing elements indexed contiguously from 0 to
// localNbItem and return the number of nodes
void create_local_Row2Row (int **local_Row2Row, int *local_nRowPerRow, int *local_RowValue, int **Row2Row, int *nRowPerRow, int *RowValue, int *RowPerm, int firstRow, int lastRow)
{
    for (int i = firstRow; i <= lastRow; i++) {
        int newRow = i - firstRow, t;
        local_nRowPerRow[newRow] = t = 0;
        local_RowValue[newRow] = RowValue[i]+1;
        local_Row2Row[newRow] = new int[nRowPerRow[i]];
        for(int j = 0; j < nRowPerRow[i]; j++)
        {
            int Row = RowPerm[Row2Row[i][j]];
            if (Row < firstRow || Row > lastRow) continue;
            Row2Row[i][t] = Row2Row[i][j];
            local_Row2Row[newRow][t++] = Row - firstRow;
        }
        nRowPerRow[i] = local_nRowPerRow[newRow] = t;
    }
}


void PartGraphKway(int **Row2Row, int *nRowPerRow, int *RowValue, int *RowPart, int localNbRow, int k, bool needCache, int PARTSIZE, int nnz)
// int PartGraphKway(int **Row2Row, int *nRowPerRow, int *RowValue, int *RowPart, int localNbRow, int PARTSIZE)
{
    int *q = new int[localNbRow];
    int lowerbound = nnz / k, first = 0;
    for(int i = 0; i < localNbRow; i++) RowPart[i] = -1;

    for(int i = 0; i < k; i++, first++)
    {
        int nbRow = 0, now = 0, curNNZ = 0, flag;
        do
        {
            flag = 0;
            for(; first < localNbRow; first++)
            {
                int row = first;
                if (RowPart[row] == -1)
                {
                    q[nbRow++] = row;
                    RowPart[row] = i;
                    curNNZ += RowValue[row];
                    flag = 1;
                    break;
                }
            }
            while(now < nbRow && curNNZ <= lowerbound)
            {
                int Row = q[now++];
                for(int j = 0; j < nRowPerRow[Row]; j++)
                {
                    int nextRow = Row2Row[Row][j];
                    if (needCache && curNNZ + RowValue[nextRow] > PARTSIZE) continue;
                    if (RowPart[nextRow] == -1)
                    {
                        q[nbRow++] = nextRow;
                        RowPart[nextRow] = i;
                        curNNZ += RowValue[nextRow];
                        if (curNNZ > lowerbound) break;
                    }
                }
            }
        } while (curNNZ <= lowerbound && flag == 1);
    }

    for(; first < localNbRow; first++)
        if (RowPart[first] == -1) RowPart[first] = first % k;

    delete[] q;


    // int *q = new int[localNbRow];
    // int nbRow = 0, now = 0, curNNZ = 0, part = 0;
    // for(int i = 0; i < localNbRow; i++) RowPart[i] = -1;
    // for(int first = 0; first < localNbRow; first++)
    // {
    //     if (RowPart[first] != -1) continue;
    //     if (curNNZ + RowValue[first] > PARTSIZE)
    //     {
    //         nbRow = now = curNNZ = 0;
    //         part++;
    //     }
    //     curNNZ += RowValue[first];
    //     q[nbRow++] = first;
    //     RowPart[first] = part;
                    
    //     while(now < nbRow)
    //     {
    //         int row = q[now++];
    //         for(int j = 0; j < nRowPerRow[row]; j++)
    //         {
    //             int nextRow = Row2Row[row][j];
    //             if (RowPart[nextRow] == -1 && curNNZ + RowValue[nextRow] <= curNNZ)
    //             {
    //                 q[nbRow++] = nextRow;
    //                 RowPart[nextRow] = part;
    //                 curNNZ += RowValue[nextRow];
    //             }
    //             else
    //                 RowPart[nextRow] = 1e9;
    //         }
    //     }
    // }
    // delete[] q;
    // return part;
}


// D&C partitioning of separators with more than MAX_ELEM_PER_PART elements
int DC::DC_partitioning (int **Row2Row, int *nRowPerRow, int *RowValue, int **local_Row2Row, int *local_nRowPerRow, int *local_RowValue, int firstRow, int lastRow, int *RowPart, bool flag)
{
    // cout << "partitioning 0 " << endl << flush;

    int localNbRow = lastRow - firstRow + 1;
    create_local_Row2Row (local_Row2Row, local_nRowPerRow, local_RowValue, Row2Row, nRowPerRow, RowValue, RowPerm, firstRow, lastRow);
    
    // cout << "partitioning 1 " << firstRow << " " << lastRow << endl << flush;

    int nnz = 0;
    for(int i = 0; i < localNbRow; i++) 
        nnz += local_RowValue[i];
    
    int parts = (nnz + PARTSIZE - 1) / PARTSIZE;

    // cout << "partitioning 2 " <<  parts << endl << flush;

    // PartGraphKway(local_Row2Row, local_nRowPerRow, RowPart, localNbRow, parts, flag);
    
    PartGraphKway(local_Row2Row, local_nRowPerRow, local_RowValue, RowPart, localNbRow, parts, flag, PARTSIZE, nnz);
    // parts = PartGraphKway(local_Row2Row, local_nRowPerRow, local_RowValue, RowPart, localNbRow, PARTSIZE);

    // cout << "partitioning 3 " << endl << flush;

    return parts;
}
