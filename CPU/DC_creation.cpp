#include <pthread.h>
#include <limits.h>
#include <cstring>
#include <iostream>
#include <cmath>
#include <assert.h>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <omp.h>
#include <queue>

#include "DC.h"

/// Initialize the content of DC nodes
void DC_node_init (DCNode *treePtr, int firstRow, int lastRow, int nbIsoRow, int *nbPartRow, bool isLeaf, int nbParts)
{
    treePtr->firstRow    = firstRow;
    treePtr->lastRow     = lastRow;
    treePtr->iso          = nullptr;
	treePtr->son		  = nullptr;
	treePtr->isLeaf		  = isLeaf;
    treePtr->nbParts      = nbParts;

    if (isLeaf == false) {
		
		treePtr->son = new DCNode*[nbParts];
		for (int i = 0; i < nbParts; i++)
			if (nbPartRow[i] > 0)
                treePtr->son[i] = new DCNode();
			else 
				treePtr->son[i] = nullptr;

        if (nbIsoRow > 0) 
            treePtr->iso = new DCNode();
    }
}


void CMK_reordering(int **Row2Row, int *nRowPerRow, int *RowValue, int *RowPerm, int *RowRev, int firstRow, int lastRow)
{
    queue<int> q;
    int local_Row2Row = lastRow - firstRow + 1;
    int *level = new int[local_Row2Row], num = 0;

    for(int i = 0; i < local_Row2Row; i++) level[i] = -1;
    
    for(int i = firstRow; i <= lastRow; i++)
    {
        if (level[i-firstRow] != -1) continue;
        level[i-firstRow] = num++;
        q.push(i);
        while(!q.empty())
        {
            int now = q.front();
            q.pop();
            for(int j = 0; j < nRowPerRow[now]; j++)
            {
                int nxt = RowPerm[Row2Row[now][j]];
                if (nxt > lastRow || nxt < firstRow) continue;
                if (level[nxt-firstRow] == -1)
                {
                    level[nxt-firstRow] = num++;
                    q.push(nxt);
                }
            }
        }
    }

    int *localRowPerm = new int [local_Row2Row];
    DC_create_permutation (localRowPerm, level, local_Row2Row);
    delete[] level;

    DC_permute (Row2Row, nRowPerRow, RowValue, RowRev, localRowPerm, local_Row2Row, firstRow);

    for(int i = firstRow; i <= lastRow; i++)
        RowPerm[RowRev[i]] = i;

    delete[] localRowPerm;
}


void DC::DC_create_level(DCNode *tree, int **Row2Row, int *nRowPerRow, int *RowValue, int firstRow, int lastRow)
{
    queue<int> q;
    int localNbRow = lastRow - firstRow + 1;
    int *level = new int[localNbRow];

    tree->level_offset = new int[LEVEL+1]();
    for(int j = firstRow; j <= lastRow; j++)
    {
        level[j-firstRow] = -1;
        for(int k = 0; k < nRowPerRow[j]; k++)
            if (RowPerm[Row2Row[j][k]] > lastRow)
            {
                level[j-firstRow] = 0;
                tree->level_offset[0]++;
                break;
            }
        if (level[j-firstRow] == 0) q.push(j);
    }
    
    while(!q.empty())
    {
        int now = q.front();
        q.pop();
        for(int j = 0; j < nRowPerRow[now]; j++)
        {
            int nxt = RowPerm[Row2Row[now][j]];
            if (nxt > lastRow) continue;
            if (level[nxt-firstRow] == -1)
            {
                level[nxt-firstRow] = min(LEVEL-1, level[now-firstRow]+1);
                tree->level_offset[level[nxt-firstRow]]++;
                q.push(nxt);
            }
        }
    }

    for(int j = firstRow; j <= lastRow; j++)
        if (level[j-firstRow] == -1)
        {
            level[j-firstRow] = LEVEL-1;
            tree->level_offset[level[j-firstRow]]++;
        }

    int *localRowPerm = new int [localNbRow];
    DC_create_permutation (localRowPerm, level, localNbRow);
    delete[] level;

    DC_permute (Row2Row, nRowPerRow, RowValue, RowRev, localRowPerm, localNbRow, firstRow);

    for(int j = firstRow; j <= lastRow; j++)
        RowPerm[RowRev[j]] = j;

    delete[] localRowPerm;

    for(int j = LEVEL; j >= 1; j--)
        tree->level_offset[j] = tree->level_offset[j-1];
    tree->level_offset[0] = 0;

    for(int j = 2; j < LEVEL+1; j++)
        tree->level_offset[j] += tree->level_offset[j-1];

    for(int j = 0; j < LEVEL+1; j++)
        tree->level_offset[j] += tree->firstRow;

    // for(int j = 0; j < LEVEL+1; j++)
    //     cout << tree->level_offset[j] << " ";
    // cout << endl << flush;

    for(int j = 0; j < LEVEL; j++)
        CMK_reordering(Row2Row, nRowPerRow, RowValue, RowPerm, RowRev, tree->level_offset[j], tree->level_offset[j+1]-1);
}



void DC_create_RowPart (int *RowPart, int **Row2Row, int *nRowPerRow, int localNbRow, int *nbPartRow, int *nbIsoRow)
{
    int tot = 0;
    pair<pair<int,int>,int> *ordering = new pair<pair<int,int>,int>[localNbRow];

	for (int i = 0; i < localNbRow; i++) {
        int colorA = RowPart[i], neighbor = 0;
		for (int j = 0; j < nRowPerRow[i]; j++) {
			int Row = Row2Row[i][j];
			if (colorA != RowPart[Row]) neighbor--;
		}
        if (neighbor == 0) nbPartRow[colorA]++;
        else 
            ordering[tot++] = make_pair(make_pair(neighbor, colorA), i);
	}
	sort(ordering, ordering+tot);

	for (int ii = 0; ii < tot; ii++) {
        int i = ordering[ii].second;
        int colorA = RowPart[i], colorB = -1;
		for (int j = 0; j < nRowPerRow[i]; j++) {
			int part = RowPart[Row2Row[i][j]];
            if (part == 1e9) continue;
			if (colorA != part) 
            {
                colorB = part;
                break;
            }
		}
        if (colorB == -1) nbPartRow[colorA]++;
        else 
        {
            RowPart[i] = 1e9;
            (*nbIsoRow)++;
        }
	}
    delete[] ordering;
}



// Create the DC and the element permutation, and compute the intervals of nodes
// and elements at each node of the tree-
void DC::DC_create  (DCNode *tree, int **Row2Row, int *nRowPerRow, int *RowValue, int globalNbRow, int firstRow, int lastRow, int recursion)
{
    int localNbRow = lastRow - firstRow + 1, nnz = 0;
    
    for(int i = firstRow; i <= lastRow; i++) nnz += RowValue[i];
    cout << firstRow << " " << lastRow << " " << nnz << endl << flush;

	if (localNbRow <= 0) {
        DC_node_init (tree, firstRow, lastRow, 0, 0, true, 0);
        // CMK_reordering(Row2Row, nRowPerRow, RowValue, RowPerm, RowRev, firstRow, lastRow);
        return;
    }
    // cout << "tree_creation 0 " << endl << flush;

    int *local_nRowPerRow = new int[localNbRow]();
    int **local_Row2Row = new int*[localNbRow];
    int *RowPart = new int [localNbRow];
    int threads = omp_get_max_threads();

    int parts = DC_partitioning (Row2Row, nRowPerRow, RowValue, local_Row2Row, local_nRowPerRow, firstRow, lastRow, RowPart, recursion < Recursion && nnz > PARTSIZE * threads);

    // cout << "nbParts = " << parts << endl;
    // cout << "tree_creation 0.5 " << endl << flush;
    int nbIsoRow = 0;
    int *nbPartRow = new int [parts]();

    if (recursion < Recursion && nnz > PARTSIZE * threads)
        DC_create_RowPart (RowPart, local_Row2Row, local_nRowPerRow, localNbRow, nbPartRow, &nbIsoRow);
    else
        for(int i = 0; i < localNbRow; i++)
            nbPartRow[RowPart[i]] ++;

    for(int i = 0; i < localNbRow; i++)
        if (local_nRowPerRow[i] > 0)
            delete[] local_Row2Row[i];
    delete[] local_nRowPerRow;
    delete[] local_Row2Row;

    // cout << "tree_creation 2 " << endl << flush;

    // Create local element permutation
    int *localRowPerm = new int [localNbRow];
    DC_create_permutation (localRowPerm, RowPart, localNbRow);
    delete[] RowPart;

    // cout << "tree_creation 3 " << endl << flush;

    DC_permute (Row2Row, nRowPerRow, RowValue, RowRev, localRowPerm, localNbRow, firstRow);
   
    // cout << "tree_creation 4 " << endl << flush;

    for(int i = firstRow; i <= lastRow; i++)
        RowPerm[RowRev[i]] = i;

    // cout << "tree_creation 5 " << endl << flush;
    delete[] localRowPerm;

    // Initialize current node    
    DC_node_init (tree, firstRow, lastRow, nbIsoRow, nbPartRow, false, parts);

    // cout << "tree_creation 6 " << nbIsoRow << endl << flush;

    tree->isLeaf = true;
    if (nbIsoRow == localNbRow) return;
    
    int res = parts;
    int *stRow = new int[parts];
    int *edRow = new int[parts];
    stRow[0] = firstRow;
    edRow[0] = stRow[0] + nbPartRow[0] - 1;

        // int sum  = 0;
        // for(int j = stRow[0]; j <= edRow[0]; j++)
        //     sum += RowValue[j];
        // cout << stRow[0] << " " << edRow[0] << " " << sum << endl << flush;

    for (int i = 1; i < parts; i++) {
        stRow[i] = edRow[i-1] + 1;
        edRow[i] = stRow[i] + nbPartRow[i] - 1;
        // int sum  = 0;
        // for(int j = stRow[i]; j <= edRow[i]; j++)
        //     sum += RowValue[j];
        // cout << stRow[i] << " " << edRow[i] << " " << sum << endl << flush;
    }

    #pragma omp parallel for
    for (int i = 0; i < parts; i++) {    
        if (nbPartRow[i] > 0)
        {
            tree->isLeaf = false;
            DC_node_init (tree->son[i], stRow[i], edRow[i], 0, 0, true, 0);
            
            if (recursion == 0 && LEVEL > 1 && nnz > PARTSIZE * threads)
                DC_create_level(tree->son[i], Row2Row, nRowPerRow, RowValue, stRow[i], edRow[i]);
            else
                CMK_reordering(Row2Row, nRowPerRow, RowValue, RowPerm, RowRev, stRow[i], edRow[i]);
        }
    }

    // int num = parts / 24;
    // int *t = new int[24]();
    // for (int i = 0; i < parts; i++) 
    // {
    //     int sum = 0;
    //     for(int j = stRow[i]; j <= edRow[i]; j++)
    //         sum += RowValue[j];
    //     t[i/num] += sum;
    // }
    // for(int i = 0; i < 24; i++)
    //     cout << t[i] << endl;

    // cout << "tree_creation 6.5 " << endl << flush;

    if (nbIsoRow > 0 && !tree->isLeaf)
		DC_create (tree->iso, Row2Row, nRowPerRow, RowValue, globalNbRow, lastRow-nbIsoRow+1, lastRow, recursion+1);

    // cout << "tree_creation 7 " << treeRoot->nbParts  << endl << flush;

    delete[] stRow, delete[] edRow;
    delete[] nbPartRow;
    // cout << "tree_creation 8 " << treeRoot->nbParts << endl << flush;
}


// Create the DC and the permutations
void DC::DC_creation (int *c2c, int *index, int globalNbRow)
{
    double start = omp_get_wtime();

    // #pragma omp parallel for
    for (int i = 0; i < globalNbRow; i++) 
        RowPerm[i] = RowRev[i] = i;
    int **Row2Row = new int*[globalNbRow];
    int *nRowPerRow = new int[globalNbRow];
    int *RowValue = new int[globalNbRow]();

    // #pragma omp parallel for
    for(int i = 0; i < globalNbRow; i++)
    {
        int t = 0;
        RowValue[i] = index[i+1]-index[i];
        Row2Row[i] = new int[RowValue[i]];
        for(int j = index[i]; j < index[i+1]; j++)
            if (c2c[j] != i)
                Row2Row[i][t++] = c2c[j];
        nRowPerRow[i] = t;
    }


    DC_create (treeRoot, Row2Row, nRowPerRow, RowValue, globalNbRow, 0, globalNbRow-1, 0);


    for(int i = 0; i < globalNbRow; i++)
        if (nRowPerRow[i] != 0)
            delete[] Row2Row[i];
    delete[] Row2Row;
    delete[] nRowPerRow;
    delete[] RowValue;

    double end = omp_get_wtime();
    cout << "build DC Time: " << end - start << endl << flush;

}


int DC::DC_get_blocks(int m, int &num_recursions, int **row_offsets, int **recursion_offsets)
{
    num_recursions = 0;
    int num_blocks = 0;
    DCNode *treePtr = treeRoot;
    while (treePtr != NULL)
    {
        num_recursions++;
        num_blocks += treePtr->nbParts;
        treePtr = treePtr->iso;
    }

    treePtr = treeRoot;
    (*row_offsets) = new int[num_blocks+1];
    (*recursion_offsets) = new int[num_recursions+1];
    num_recursions = num_blocks = 0;
    while (treePtr != NULL)
    {
        (*recursion_offsets)[num_recursions++] = num_blocks;
        cout << treePtr->nbParts << endl << flush;
        for (int i = 0; i < treePtr->nbParts; i++)
            if (treePtr->son[i] != NULL)
                (*row_offsets)[num_blocks++] = treePtr->son[i]->firstRow;
        treePtr = treePtr->iso;
    }
    (*recursion_offsets)[num_recursions] = num_blocks;
    (*row_offsets)[num_blocks] = m;

    return num_blocks;
}



int DC::DC_get_blocks_level(int m, int &num_recursions, int **row_offsets, int **recursion_offsets)
{
    int num_blocks = 0;
    num_recursions = 1;
    DCNode *treePtr = treeRoot->iso;
    for(int i = 0; i < treeRoot->nbParts; i++)
        if (treeRoot->son[i] != NULL) num_blocks += LEVEL;

    while (treePtr != NULL)
    {
        num_recursions++;
        num_blocks += treePtr->nbParts;
        treePtr = treePtr->iso;
    }

    treePtr = treeRoot->iso;
    (*row_offsets) = new int[num_blocks+1];
    (*recursion_offsets) = new int[num_recursions+1];
    num_recursions = num_blocks = 0;

    cout << treeRoot->nbParts << endl << flush;
    (*recursion_offsets)[num_recursions++] = num_blocks;
    for(int i = 0; i < treeRoot->nbParts; i++)
    {
        if (treeRoot->son[i] == NULL) continue;
        DCNode *ptr = treeRoot->son[i];
        for(int j = 0; j < LEVEL; j++)
            (*row_offsets)[num_blocks++] = ptr->level_offset[j];
    }

    while (treePtr != NULL)
    {
        (*recursion_offsets)[num_recursions++] = num_blocks;
        cout << treePtr->nbParts << endl << flush;
        for (int i = 0; i < treePtr->nbParts; i++)
            if (treePtr->son[i] != NULL)
                (*row_offsets)[num_blocks++] = treePtr->son[i]->firstRow;
        treePtr = treePtr->iso;
    }
    (*recursion_offsets)[num_recursions] = num_blocks;
    (*row_offsets)[num_blocks] = m;

    return num_blocks;
}




int* DC::DC_get_RowPerm()
{
    return RowPerm;
}

int* DC::DC_get_RowRev()
{
    return RowRev;
}
