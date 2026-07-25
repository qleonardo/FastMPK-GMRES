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
    int localNbRow = lastRow - firstRow + 1;
    int *level = new int[localNbRow], num = 0;
    pair<int, int> *ordering = new pair<int, int>[localNbRow];

    for(int i = 0; i < localNbRow; i++) 
    {
        level[i] = -1;
        ordering[i] = make_pair(RowValue[i+firstRow], i+firstRow);
    }
    sort(ordering, ordering+localNbRow);
    
    for(int ii = 0; ii < localNbRow; ii++)
    {
        int i = ordering[ii].second;
        if (level[i-firstRow] != -1) continue;
        level[i-firstRow] = num++;
        q.push(i);
        while(!q.empty())
        {
            int now = q.front();
            q.pop();
            vector<pair<int,int> > tmp;
            for(int j = 0; j < nRowPerRow[now]; j++)
            {
                int nxt = RowPerm[Row2Row[now][j]];
                if (nxt > lastRow || nxt < firstRow) continue;
                if (level[nxt-firstRow] == -1) 
                    tmp.push_back(make_pair(RowValue[nxt], nxt));
            }
            sort(tmp.begin(), tmp.end());
            for(int j = 0; j < tmp.size(); j++)
            {
                int nxt = tmp[j].second;
                level[nxt-firstRow] = num++;
                q.push(nxt);
            }
        }
    }
    delete[] ordering;

    for(int i = 0; i < localNbRow; i++) 
        level[i] = num - level[i] - 1;
    int *localRowPerm = new int [localNbRow];
    DC_create_permutation (localRowPerm, level, localNbRow);
    delete[] level;

    DC_permute (Row2Row, nRowPerRow, RowValue, RowRev, localRowPerm, localNbRow, firstRow);

    for(int i = firstRow; i <= lastRow; i++)
        RowPerm[RowRev[i]] = i;

    delete[] localRowPerm;
}


void DC_create_RowPart (int *RowPart, int **Row2Row, int *nRowPerRow, int localNbRow, int *nbPartRow, int *nbIsoRow)
{
    // for(int i = 0; i < localNbRow; i++)
    //     if (RowPart[i] == 1e9) (*nbIsoRow)++;
    //         else nbPartRow[RowPart[i]]++;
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

int find(int *f, int x)
{
    return f[x] == x ? x : f[x] = find(f, f[x]);
}

int DC_Part_Merge (int *RowPart, int **Row2Row, int *nRowPerRow, int *RowValue, int localNbRow, int *nbPartRow, int nbparts, int PARTSIZE)
{
    pair<int, int> *part_size = new pair<int, int>[nbparts]();
	for (int i = 0; i < localNbRow; i++) {
        if (RowPart[i] == 1e9) continue;
        part_size[RowPart[i]].first += RowValue[i];
    }

    int *f = new int[nbparts];
    priority_queue<pair<int, int>> q_max;
    priority_queue<pair<int, int>, vector<pair<int, int> >, greater<pair<int, int> > > q_min;

    int t = nbparts;
    for(int i = 0; i < nbparts; i++)
    {
        part_size[i].second = f[i] = i;
        if (part_size[i].first > PARTSIZE)
        {
            // cout << "ERROR!!!! " << i << " " << part_size[i].first << endl << flush;
            continue;
        }
        q_max.push(part_size[i]);
        q_min.push(part_size[i]);
    }

    while(!q_min.empty())
    {
        pair<int, int> mn = q_min.top();
        q_min.pop();
        mn = part_size[find(f, mn.second)];

        while(!q_max.empty())
        {
            pair<int, int> mx = q_max.top();
            q_max.pop();

            mx = part_size[find(f, mx.second)];
            
            if (mx.first + mn.first > PARTSIZE) continue;
            if (find(f, mn.second) == find(f, mx.second)) continue;

            // merge
            mn.first += mx.first;
            part_size[mn.second].first += mx.first;
            t--;
            // cout << mn.second << " Merge with " << mx.second << " " << mn.first << endl;
            f[find(f, mx.second)] = find(f, mn.second);
            q_max.push(mn);
            q_min.push(mn);
            break;
        }

        if (t <= 108) break;
    }

    int parts = 0;
    vector<int> part_num;
    for(int i = 0; i < nbparts; i++)
    {
        if (find(f, i) == i) 
        {
            part_size[parts] = make_pair(0,0);
            nbPartRow[parts++] = 0;
            part_num.push_back(i);
        }
    }
    
	for (int i = 0; i < localNbRow; i++) {
        if (RowPart[i] == 1e9) continue;
        RowPart[i] = lower_bound(part_num.begin(), part_num.end(), find(f, RowPart[i])) - part_num.begin();
        nbPartRow[RowPart[i]]++;
        part_size[RowPart[i]].first += RowValue[i];
    }

    return parts;
}



// Create the DC and the element permutation, and compute the intervals of nodes
// and elements at each node of the tree-
void DC::DC_create  (DCNode *tree, int **Row2Row, int *nRowPerRow, int *RowValue, int globalNbRow, int firstRow, int lastRow, int recursion)
{
    int localNbRow = lastRow - firstRow + 1, nnz = 0;
    
    for(int i = firstRow; i <= lastRow; i++) nnz += RowValue[i];
    cout << firstRow << " " << lastRow << " " << nnz << endl << flush;

	if (localNbRow <= 0 || recursion == Recursion || nnz <= 216 * PARTSIZE) {
        DC_node_init (tree, firstRow, lastRow, 0, 0, true, 0);
        // CMK_reordering(Row2Row, nRowPerRow, RowValue, RowPerm, RowRev, firstRow, lastRow);
        return;
    }
    // cout << "tree_creation 0 " << endl << flush;

    int *local_nRowPerRow = new int[localNbRow]();
    int **local_Row2Row = new int*[localNbRow];
    int *local_RowValue = new int[localNbRow];
    int *RowPart = new int [localNbRow];
    // int threads = 432;

    int parts = DC_partitioning (Row2Row, nRowPerRow, RowValue, local_Row2Row, local_nRowPerRow, local_RowValue, firstRow, lastRow, RowPart, recursion < Recursion);

    // cout << "tree_creation 0.5 " << endl << flush;
    int nbIsoRow = 0;
    int *nbPartRow = new int [parts]();

    // if (recursion < Recursion && nnz > PARTSIZE * threads)
    DC_create_RowPart (RowPart, local_Row2Row, local_nRowPerRow, localNbRow, nbPartRow, &nbIsoRow);
    parts = DC_Part_Merge (RowPart, local_Row2Row, local_nRowPerRow, local_RowValue, localNbRow, nbPartRow, parts, PARTSIZE);
    // else
    //     for(int i = 0; i < localNbRow; i++)
    //         nbPartRow[RowPart[i]] ++;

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
            // CMK_reordering(Row2Row, nRowPerRow, RowValue, RowPerm, RowRev, stRow[i], edRow[i]);
        }
    }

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


    // CMK_reordering(Row2Row, nRowPerRow, RowValue, RowPerm, RowRev, 0, globalNbRow-1);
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

int DC::DC_get_GPU_Groups(int **row_offsets, int *blocks)
{
    int level = 0;
    DCNode *treePtr = treeRoot;
    while (treePtr != NULL && treePtr->nbParts > 0)
    {
        row_offsets[level] = new int[treePtr->nbParts+1];
        blocks[level] = 0;
        int j = 0;
        for (int i = 0; i < treePtr->nbParts; i++)
        {
            DCNode *ptr = treePtr->son[i];
            if (ptr != NULL && ptr->lastRow >= ptr->firstRow) 
            {
                j = ptr->lastRow+1;
                row_offsets[level][blocks[level]++] = ptr->firstRow;
            }
        }
        row_offsets[level][blocks[level]] = j;
        cout << blocks[level] << endl << flush;
        level++;
        treePtr = treePtr->iso;
    }
    if (treePtr != NULL)
    {
        row_offsets[level] = new int[2];
        blocks[level] = 1;

        row_offsets[level][0] = treePtr->firstRow;
        row_offsets[level][1] = treePtr->lastRow+1;
        level++;
    }
    return level;
}

int* DC::DC_get_RowPerm()
{
    return RowPerm;
}

int* DC::DC_get_RowRev()
{
    return RowRev;
}
